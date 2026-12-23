%% optimal parameter design of non-uniform multiple tuned mass dampers
warning off
close all
clear
clc

parallel.gpu.enableCUDAForwardCompatibility(true)
gpuDevice

baseSeed = 42;
rng(baseSeed,'twister');
totalTimer = tic;

%% 1
dataDir = 'MTMD_multi_condition_dataset';
trainFile = fullfile(dataDir,'MTMD_training_dataset.csv');
validationFile = fullfile(dataDir,'MTMD_validation_dataset.csv');
testFile = fullfile(dataDir,'MTMD_test_dataset.csv');

outputDir = 'MTMD_conditional_tandem_output';
if ~isfolder(outputDir), mkdir(outputDir); end

trainRatio = 0.70;
valRatio = 0.15;
testRatio = 0.15;

forwardWidth = 256;
numResBlocks = 1;
forwardHeadWidth = 256;
forwardDropoutRate = 0.10;
forwardMaxEpochs = 500;
forwardBatchSize = 512;
forwardLearnRate = 1e-3;
forwardL2 = 1e-5;
lowFraction = 0.10;
lowCopies = 5;

inverseWidth = 256;
inverseWarmEpochs = 500;
inverseFineEpochs = 500;
inverseConditionCount = 256;
inverseBatchSize = 128;
inverseLearnRate = 1e-3;
inverseL2 = 1e-5;
inverseAnchorWeight = 1.0;
stageAForwardWeight = 1.0;
stageBLearnRate = 0.20*inverseLearnRate;
stageBMinLearnRate = 1e-4*inverseLearnRate;
stageBImprovementTolerance = 1e-7;
stageBForwardWeight = 0;

localForwardEpochs = 50;
localForwardLearnRate = 0.10*forwardLearnRate;
localSearchEpochs = inverseFineEpochs;
localSearchLearnRate = 1e-2;
localSearchAnchorWeight = 0.02;
localEliteFraction = lowFraction;
queryNeighborCount = 4;

gradientShapBaselineCount = 100;
gradientShapPathSteps = 100;
shapExplainCount = 200;

%% 2
requiredFunctions = {'trainNetwork','featureInputLayer', ...
    'fullyConnectedLayer','additionLayer','layerGraph','trainingOptions', ...
    'dlnetwork','dlarray','dlfeval','adamupdate','scatteredInterpolant'};
for functionId = 1:numel(requiredFunctions)
    assert(exist(requiredFunctions{functionId},'file')~=0, ...
        '缺少函数%s，请检查Deep Learning Toolbox。', ...
        requiredFunctions{functionId});
end

% dlgradient在部分MATLAB版本中作为dlarray方法实现，不能只用
% exist('dlgradient','file')判断，否则会把已安装的函数误判为缺失。
dlarrayMethodNames = methods('dlarray');
hasDlgradientMethod = any(strcmp(dlarrayMethodNames,'dlgradient'));
hasDlgradientFile = exist('dlgradient','file')~=0 || ...
    exist('dlgradient','builtin')~=0;
assert(hasDlgradientMethod || hasDlgradientFile, ...
    ['当前MATLAB确实不支持dlgradient。条件串联反向训练至少需要', ...
    '支持自动微分的Deep Learning Toolbox版本。']);
assert(isfile(trainFile),'找不到训练集：%s',trainFile);
assert(isfile(validationFile),'找不到验证集：%s',validationFile);
assert(isfile(testFile),'找不到测试集：%s',testFile);
assert(abs(trainRatio+valRatio+testRatio-1)<1e-12, ...
    '训练、验证、测试比例之和必须为1。');
assert(stageBLearnRate>0 && stageBMinLearnRate>0 && ...
    stageBMinLearnRate<=stageBLearnRate, ...
    '阶段B学习率设置无效。');

trainTable = readtable(trainFile);
validationTable = readtable(validationFile);
testTable = readtable(testFile);
expectedColumns = {'zeta_p','mu_total','r1','r2','r3','r4','r5', ...
    'zeta1','zeta2','zeta3','zeta4','zeta5','DMF'};
assert(isequal(trainTable.Properties.VariableNames,expectedColumns) && ...
    isequal(validationTable.Properties.VariableNames,expectedColumns) && ...
    isequal(testTable.Properties.VariableNames,expectedColumns), ...
    '三个数据文件的列名或顺序与12输入+1输出要求不一致。');

trainData = trainTable{:,:};
validationData = validationTable{:,:};
testData = testTable{:,:};
assert(all(isfinite(trainData(:))) && all(isfinite(validationData(:))) && ...
    all(isfinite(testData(:))),'数据包含NaN或Inf。');
assert(all(trainData(:,13)>0) && all(validationData(:,13)>0) && ...
    all(testData(:,13)>0),'DMF必须严格大于0。');

nTrain = size(trainData,1);
nVal = size(validationData,1);
nTest = size(testData,1);
nTotal = nTrain+nVal+nTest;
assert(abs(nTrain/nTotal-trainRatio)<1e-12 && ...
    abs(nVal/nTotal-valRatio)<1e-12 && ...
    abs(nTest/nTotal-testRatio)<1e-12, ...
    '三个文件的实际样本比例不是0.70/0.15/0.15。');

numFeatures = 12;
XTrain = trainData(:,1:12);
yTrain = trainData(:,13);
XVal = validationData(:,1:12);
yVal = validationData(:,13);
XTest = testData(:,1:12);
yTest = testData(:,13);

fprintf('\n数据划分：训练=%d，验证=%d，测试=%d，总计=%d。\n', ...
    nTrain,nVal,nTest,nTotal);

%% 3
inputMu = mean(XTrain,1);
inputSigma = std(XTrain,0,1);
inputSigma(inputSigma<1e-12) = 1;
XTrainN = (XTrain-inputMu)./inputSigma;
XValN = (XVal-inputMu)./inputSigma;
XTestN = (XTest-inputMu)./inputSigma;

logYTrain = log(yTrain);
outputMu = mean(logYTrain);
outputSigma = std(logYTrain);
if outputSigma<1e-12, outputSigma = 1; end
yTrainN = (logYTrain-outputMu)./outputSigma;
yValN = (log(yVal)-outputMu)./outputSigma;
yTestN = (log(yTest)-outputMu)./outputSigma;

sortedYTrain = sort(yTrain);
lowThreshold = sortedYTrain(max(1,ceil(lowFraction*nTrain)));

augmentationConditions = unique(XTrain(:,1:2),'rows','sorted');
lowIndex = zeros(0,1);
for conditionId = 1:size(augmentationConditions,1)
    conditionRows = find( ...
        abs(XTrain(:,1)-augmentationConditions(conditionId,1))<1e-12 & ...
        abs(XTrain(:,2)-augmentationConditions(conditionId,2))<1e-12);
    [~,localOrder] = sort(yTrain(conditionRows),'ascend');
    localLowCount = max(1,ceil(lowFraction*numel(conditionRows)));
    lowIndex = [lowIndex;conditionRows(localOrder(1:localLowCount))]; %#ok<AGROW>
end
extraIndex = repmat(lowIndex,lowCopies-1,1);
XTrainAugN = [XTrainN;XTrainN(extraIndex,:)];
yTrainAugN = [yTrainN;yTrainN(extraIndex,:)];
fprintf('按%d个工况分别增强低DMF样本，共选中%d个基础样本。\n', ...
    size(augmentationConditions,1),numel(lowIndex));

conditionRange = [min(XTrain(:,1:2),[],1);max(XTrain(:,1:2),[],1)];
frequencyRange = [min(XTrain(:,3:7),[],'all'),max(XTrain(:,3:7),[],'all')];
dampingRange = [min(XTrain(:,8:12),[],'all'),max(XTrain(:,8:12),[],'all')];

%% 4
rng(baseSeed,'twister');
forwardGraph = layerGraph();
stemLayers = [ ...
    featureInputLayer(numFeatures,'Normalization','none','Name','input')
    fullyConnectedLayer(forwardWidth,'Name','stem_fc')
    reluLayer('Name','stem_relu')];
forwardGraph = addLayers(forwardGraph,stemLayers);
previousName = 'stem_relu';

for blockId = 1:numResBlocks
    blockLayers = [ ...
        fullyConnectedLayer(forwardWidth,'Name',sprintf('block%d_fc1',blockId))
        reluLayer('Name',sprintf('block%d_relu1',blockId))
        dropoutLayer(forwardDropoutRate,'Name',sprintf('block%d_dropout',blockId))
        fullyConnectedLayer(forwardWidth,'Name',sprintf('block%d_fc2',blockId))];
    addName = sprintf('block%d_add',blockId);
    outName = sprintf('block%d_out',blockId);
    forwardGraph = addLayers(forwardGraph,blockLayers);
    forwardGraph = addLayers(forwardGraph,additionLayer(2,'Name',addName));
    forwardGraph = addLayers(forwardGraph,reluLayer('Name',outName));
    forwardGraph = connectLayers(forwardGraph,previousName, ...
        sprintf('block%d_fc1',blockId));
    forwardGraph = connectLayers(forwardGraph,sprintf('block%d_fc2',blockId), ...
        [addName '/in1']);
    forwardGraph = connectLayers(forwardGraph,previousName,[addName '/in2']);
    forwardGraph = connectLayers(forwardGraph,addName,outName);
    previousName = outName;
end

headLayers = [ ...
    fullyConnectedLayer(forwardHeadWidth,'Name','head_fc')
    reluLayer('Name','head_relu')
    dropoutLayer(forwardDropoutRate,'Name','head_dropout')
    fullyConnectedLayer(1,'Name','prediction')
    regressionLayer('Name','regression_output')];
forwardGraph = addLayers(forwardGraph,headLayers);
forwardGraph = connectLayers(forwardGraph,previousName,'head_fc');

iterationsPerEpoch = max(1,floor(size(XTrainAugN,1)/forwardBatchSize));
forwardOptions = trainingOptions('adam', ...
    'MaxEpochs',forwardMaxEpochs, ...
    'MiniBatchSize',forwardBatchSize, ...
    'InitialLearnRate',forwardLearnRate, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',100, ...
    'LearnRateDropFactor',0.1, ...
    'L2Regularization',forwardL2, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{XValN,yValN}, ...
    'ValidationFrequency',iterationsPerEpoch, ...
    'ValidationPatience',Inf, ...
    'ExecutionEnvironment','gpu', ...
    'Verbose',true, ...
    'Plots','training-progress');

fprintf('\n开始训练12输入正向ResDNN……\n');
[forwardNet,forwardInfo] = trainNetwork( ...
    XTrainAugN,yTrainAugN,forwardGraph,forwardOptions);
forwardElapsed = toc(totalTimer);

trainingLoss = forwardInfo.TrainingLoss(:);
validationLoss = forwardInfo.ValidationLoss(:);
expectedForwardIterations = forwardMaxEpochs*iterationsPerEpoch;
assert(numel(trainingLoss)==expectedForwardIterations, ...
    ['正向ResDNN没有完成严格的%d个epoch：预期%d个iteration，', ...
    '实际%d个。请确认训练没有被手动中止。'], ...
    forwardMaxEpochs,expectedForwardIterations,numel(trainingLoss));

epochVector = (1:forwardMaxEpochs)';
trainingLossByEpoch = nan(forwardMaxEpochs,1);
validationLossByEpoch = nan(forwardMaxEpochs,1);
for epochId = 1:forwardMaxEpochs
    currentIndex = (epochId-1)*iterationsPerEpoch+1: ...
        epochId*iterationsPerEpoch;
    currentLoss = trainingLoss(currentIndex);
    currentLoss = currentLoss(isfinite(currentLoss));
    assert(~isempty(currentLoss),'第%d个epoch没有有效训练损失。',epochId);
    trainingLossByEpoch(epochId) = mean(currentLoss);

    validationIteration = epochId*iterationsPerEpoch;
    assert(validationIteration<=numel(validationLoss) && ...
        isfinite(validationLoss(validationIteration)), ...
        ['第%d个epoch没有验证损失，请保持ValidationFrequency', ...
        '=iterationsPerEpoch。'],epochId);
    validationLossByEpoch(epochId) = ...
        validationLoss(validationIteration);
end

assert(forwardMaxEpochs==500 && ...
    numel(trainingLossByEpoch)==500 && ...
    numel(validationLossByEpoch)==500 && ...
    all(isfinite(trainingLossByEpoch)) && ...
    all(isfinite(validationLossByEpoch)), ...
    '训练集和验证集损失必须各自包含严格500个有效epoch点。');

forwardLossHistoryTable = table(epochVector,trainingLossByEpoch, ...
    validationLossByEpoch, ...
    'VariableNames',{'Epoch','TrainingLoss','ValidationLoss'});
writetable(forwardLossHistoryTable,fullfile(outputDir, ...
    'ResDNN_training_validation_loss_500epochs.csv'));

figure('Color','w','Position',[120 100 820 560]);
semilogy(epochVector,max(trainingLossByEpoch,eps), ...
    'LineWidth',1.5,'Color',[0.12 0.47 0.71]); hold on
semilogy(epochVector,max(validationLossByEpoch,eps), ...
    'LineWidth',1.7,'Color',[0.85 0.33 0.10]);
xlabel('Epoch'); ylabel('Loss');
legend('Training Loss','Validation Loss','Location','northeast');
xlim([1,500]);
xticks([1,100,200,300,400,500]);
grid on; box on;
set(gca,'TickDir','in','Layer','top','LineWidth',1.2, ...
    'FontName','Times New Roman','FontSize',14);
exportgraphics(gcf,fullfile(outputDir,'ResDNN_training_validation_loss.png'), ...
    'Resolution',300);
savefig(gcf,fullfile(outputDir,'ResDNN_training_validation_loss.fig'));

%% 5
trainPredN = predict(forwardNet,XTrainN,'MiniBatchSize',1024);
valPredN = predict(forwardNet,XValN,'MiniBatchSize',1024);
testPredN = predict(forwardNet,XTestN,'MiniBatchSize',1024);
trainPred = exp(outputMu+outputSigma*trainPredN(:));
valPred = exp(outputMu+outputSigma*valPredN(:));
testPred = exp(outputMu+outputSigma*testPredN(:));

truthSets = {yTrain,yVal,yTest};
predictionSets = {trainPred,valPred,testPred};
setNames = {'Train';'Validation';'Test'};
metricRows = zeros(3,8);
for setId = 1:3
    truth = truthSets{setId};
    prediction = predictionSets{setId};
    errorValue = prediction-truth;
    lowMask = truth<=lowThreshold;
    if any(lowMask)
        lowRMSE = sqrt(mean(errorValue(lowMask).^2));
        lowMAE = mean(abs(errorValue(lowMask)));
    else
        lowRMSE = NaN;
        lowMAE = NaN;
    end
    metricRows(setId,:) = [numel(truth),sqrt(mean(errorValue.^2)), ...
        mean(abs(errorValue)), ...
        1-sum(errorValue.^2)/max(sum((truth-mean(truth)).^2),eps), ...
        mean(errorValue),100*mean(abs(errorValue)./max(abs(truth),1e-12)), ...
        lowRMSE,lowMAE];
end
metricsTable = array2table(metricRows,'VariableNames', ...
    {'N','RMSE','MAE','R2','MBE','MAPE_percent','LowDMF_RMSE','LowDMF_MAE'});
metricsTable = addvars(metricsTable,setNames,'Before',1, ...
    'NewVariableNames','Dataset');
writetable(metricsTable,fullfile(outputDir,'Tandem_forward_metrics.csv'));
disp(metricsTable)

datasetColumn = [repmat("Train",nTrain,1);repmat("Validation",nVal,1); ...
    repmat("Test",nTest,1)];
predictionTable = table(datasetColumn,[yTrain;yVal;yTest], ...
    [trainPred;valPred;testPred], ...
    'VariableNames',{'Dataset','TrueDMF','ForwardPredictedDMF'});
writetable(predictionTable, ...
    fullfile(outputDir,'Tandem_forward_all_predictions.csv'));

figure('Color','w','Position',[80 80 1100 430]);
subplot(1,2,1)
[truthSorted,order] = sort(yTest);
plot(truthSorted,'LineWidth',1.4,'Color',[0.12 0.47 0.71]); hold on
plot(testPred(order),'LineWidth',1.1,'Color',[0.90 0.42 0.10]);
xlabel('测试样本（按真实DMF升序）'); ylabel('DMF');
legend('真实值','ResDNN预测值','Location','best'); grid on; box on
subplot(1,2,2)
scatter(yTest,testPred,18,[0.15 0.60 0.45],'filled'); hold on
axisLimit = [min([yTest;testPred]),max([yTest;testPred])];
if diff(axisLimit)<eps
    axisLimit = axisLimit+[-1,1]*max(abs(axisLimit(1)),1)*0.01;
end
plot(axisLimit,axisLimit,'k--','LineWidth',1.2);
xlim(axisLimit); ylim(axisLimit); axis square; grid on; box on
xlabel('测试集真实DMF'); ylabel('ResDNN预测DMF');
title(sprintf('R^2=%.5f, RMSE=%.5g',metricRows(3,4),metricRows(3,2)));
exportgraphics(gcf,fullfile(outputDir,'ResDNN_test_evaluation.png'), ...
    'Resolution',300);

%% 6
frozenGraph = layerGraph(forwardNet);
frozenGraph = removeLayers(frozenGraph,'regression_output');
frozenForwardNet = dlnetwork(frozenGraph);
frozenForwardSnapshot = frozenForwardNet.Learnables.Value;

%% 7
conditionTarget = unique(XTrain(:,1:2),'rows','sorted');
nSeenConditions = size(conditionTarget,1);
parameterTarget = nan(nSeenConditions,10);
empiricalBestDMF = nan(nSeenConditions,1);
empiricalBestTrainingRow = nan(nSeenConditions,1);

for conditionId = 1:nSeenConditions
    conditionMask = abs(XTrain(:,1)-conditionTarget(conditionId,1))<1e-12 & ...
        abs(XTrain(:,2)-conditionTarget(conditionId,2))<1e-12;
    conditionRows = find(conditionMask);
    assert(~isempty(conditionRows), ...
        '训练集中工况(zeta_p=%.6g,mu=%.6g)没有样本。', ...
        conditionTarget(conditionId,1),conditionTarget(conditionId,2));
    [empiricalBestDMF(conditionId),localBestId] = ...
        min(yTrain(conditionRows));
    empiricalBestTrainingRow(conditionId) = conditionRows(localBestId);
    parameterTarget(conditionId,:) = ...
        XTrain(empiricalBestTrainingRow(conditionId),3:12);
end

assert(all(isfinite(empiricalBestDMF)) && all(empiricalBestDMF>0), ...
    '训练集经验最低DMF无效。');

empiricalParameterTarget = parameterTarget;
localOptimizedParameter = parameterTarget;
localExpertPredictedDMF = nan(nSeenConditions,1);
globalTargetPredictedDMF = nan(nSeenConditions,1);
localOptimizationAccepted = false(nSeenConditions,1);
localParameterLowerLibrary = nan(nSeenConditions,10);
localParameterUpperLibrary = nan(nSeenConditions,10);
globalParameterLower = [repmat(frequencyRange(1),1,5), ...
    repmat(dampingRange(1),1,5)];
globalParameterUpper = [repmat(frequencyRange(2),1,5), ...
    repmat(dampingRange(2),1,5)];
globalParameterWidth = globalParameterUpper-globalParameterLower;

fprintf('\n开始逐工况独立局部训练……\n');
for conditionId = 1:nSeenConditions
    conditionMask = abs(XTrain(:,1)-conditionTarget(conditionId,1))<1e-12 & ...
        abs(XTrain(:,2)-conditionTarget(conditionId,2))<1e-12;
    conditionRows = find(conditionMask);
    [~,conditionOrder] = sort(yTrain(conditionRows),'ascend');
    localEliteCount = max(2,ceil(localEliteFraction*numel(conditionRows)));
    localEliteCount = min(localEliteCount,numel(conditionRows));
    localEliteRows = conditionRows(conditionOrder(1:localEliteCount));

    localParameterLower = min(XTrain(localEliteRows,3:12),[],1);
    localParameterUpper = max(XTrain(localEliteRows,3:12),[],1);
    minimumLocalSpan = max(1e-6*globalParameterWidth,1e-10);
    narrowMask = localParameterUpper-localParameterLower<minimumLocalSpan;
    localParameterLower(narrowMask) = max( ...
        globalParameterLower(narrowMask), ...
        empiricalParameterTarget(conditionId,narrowMask)- ...
        0.5*minimumLocalSpan(narrowMask));
    localParameterUpper(narrowMask) = min( ...
        globalParameterUpper(narrowMask), ...
        empiricalParameterTarget(conditionId,narrowMask)+ ...
        0.5*minimumLocalSpan(narrowMask));
    localParameterSpan = max(localParameterUpper-localParameterLower,1e-12);
    localParameterLowerLibrary(conditionId,:) = localParameterLower;
    localParameterUpperLibrary(conditionId,:) = localParameterUpper;

    % 保留全局ResDNN结构和权重，只对当前工况进行短程局部微调。
    localForwardGraph = layerGraph(forwardNet);
    localForwardOptions = trainingOptions('adam', ...
        'MaxEpochs',localForwardEpochs, ...
        'MiniBatchSize',min(forwardBatchSize,numel(conditionRows)), ...
        'InitialLearnRate',localForwardLearnRate, ...
        'L2Regularization',forwardL2, ...
        'Shuffle','every-epoch', ...
        'ExecutionEnvironment','gpu', ...
        'Verbose',false,'Plots','none');
    localForwardNet = trainNetwork(XTrainN(conditionRows,:), ...
        yTrainN(conditionRows),localForwardGraph,localForwardOptions);
    localFrozenGraph = removeLayers(layerGraph(localForwardNet), ...
        'regression_output');
    localFrozenNet = dlnetwork(localFrozenGraph);

    initialUnit = (empiricalParameterTarget(conditionId,:)- ...
        localParameterLower)./localParameterSpan;
    initialUnit = min(max(initialUnit,1e-6),1-1e-6);
    dlLocalUnit = dlarray(initialUnit','CB');
    dlLocalCondition = dlarray(conditionTarget(conditionId,:)','CB');
    dlLocalLower = dlarray(localParameterLower','CB');
    dlLocalSpan = dlarray(localParameterSpan','CB');
    dlInitialUnit = dlarray(initialUnit','CB');
    firstMoment = zeros(10,1);
    secondMoment = zeros(10,1);
    bestLocalLoss = inf;
    bestLocalUnit = initialUnit';

    for localEpoch = 1:localSearchEpochs
        currentUnitData = double(gather(extractdata(dlLocalUnit)));
        [localLoss,localGradient] = dlfeval(@localParameterGradients, ...
            localFrozenNet,dlLocalUnit,dlLocalCondition, ...
            dlLocalLower,dlLocalSpan,dlInitialUnit, ...
            inputMu,inputSigma,outputMu,outputSigma, ...
            empiricalBestDMF(conditionId),localSearchAnchorWeight);
        localLossValue = double(gather(extractdata(localLoss)));
        if localLossValue<bestLocalLoss
            bestLocalLoss = localLossValue;
            bestLocalUnit = currentUnitData;
        end
        gradientData = double(gather(extractdata(localGradient)));
        firstMoment = 0.9*firstMoment+0.1*gradientData;
        secondMoment = 0.999*secondMoment+0.001*(gradientData.^2);
        correctedFirst = firstMoment/(1-0.9^localEpoch);
        correctedSecond = secondMoment/(1-0.999^localEpoch);
        unitData = currentUnitData- ...
            localSearchLearnRate*correctedFirst./ ...
            (sqrt(correctedSecond)+1e-8);
        unitData = min(max(unitData,1e-6),1-1e-6);

        % 仅保持频率比严格递增；阻尼比不排序、不累加、不设步长。
        projectedParameter = localParameterLower'+ ...
            localParameterSpan'.*unitData;
        projectedParameter(1:5) = sort(projectedParameter(1:5),'ascend');
        projectedParameter = min(max(projectedParameter, ...
            localParameterLower'),localParameterUpper');
        if any(diff(projectedParameter(1:5))<=0)
            projectedParameter(1:5) = ...
                empiricalParameterTarget(conditionId,1:5)';
        end
        unitData = (projectedParameter-localParameterLower')./ ...
            localParameterSpan';
        dlLocalUnit = dlarray(min(max(unitData,1e-6),1-1e-6),'CB');

    end

    candidateParameter = (localParameterLower'+ ...
        localParameterSpan'.*bestLocalUnit)';
    candidateParameter(1:5) = sort(candidateParameter(1:5),'ascend');
    candidateParameter = min(max(candidateParameter, ...
        globalParameterLower),globalParameterUpper);
    if any(diff(candidateParameter(1:5))<=0)
        candidateParameter(1:5) = ...
            empiricalParameterTarget(conditionId,1:5);
    end

    localBaselineInputN = ([conditionTarget(conditionId,:), ...
        empiricalParameterTarget(conditionId,:)]-inputMu)./inputSigma;
    localCandidateInputN = ([conditionTarget(conditionId,:), ...
        candidateParameter]-inputMu)./inputSigma;
    localBaselineDMF = exp(outputMu+outputSigma*predict( ...
        localForwardNet,localBaselineInputN));
    localCandidateDMF = exp(outputMu+outputSigma*predict( ...
        localForwardNet,localCandidateInputN));
    globalBaselineDMF = exp(outputMu+outputSigma*predict( ...
        forwardNet,localBaselineInputN));
    globalCandidateDMF = exp(outputMu+outputSigma*predict( ...
        forwardNet,localCandidateInputN));
    localBaselineDMF = double(gather(localBaselineDMF));
    localCandidateDMF = double(gather(localCandidateDMF));
    globalBaselineDMF = double(gather(globalBaselineDMF));
    globalCandidateDMF = double(gather(globalCandidateDMF));

    if localCandidateDMF<=localBaselineDMF
        localOptimizedParameter(conditionId,:) = candidateParameter;
        localExpertPredictedDMF(conditionId) = localCandidateDMF;
        globalTargetPredictedDMF(conditionId) = globalCandidateDMF;
        localOptimizationAccepted(conditionId) = true;
    else
        localOptimizedParameter(conditionId,:) = ...
            empiricalParameterTarget(conditionId,:);
        localExpertPredictedDMF(conditionId) = localBaselineDMF;
        globalTargetPredictedDMF(conditionId) = globalBaselineDMF;
    end

    if conditionId==1 || mod(conditionId,5)==0 || ...
            conditionId==nSeenConditions
        fprintf(['局部工况%d/%d：zeta_p=%.4f，mu=%.4f，', ...
            '采用局部探索=%d。\n'],conditionId,nSeenConditions, ...
            conditionTarget(conditionId,1),conditionTarget(conditionId,2), ...
            localOptimizationAccepted(conditionId));
    end
end

parameterTarget = localOptimizedParameter;
conditionReferenceDMF = globalTargetPredictedDMF;
assert(all(isfinite(conditionReferenceDMF)) && ...
    all(conditionReferenceDMF>0), ...
    '逐工况局部近优标签对应的DMF无效。');

conditionBestLogInterpolant = scatteredInterpolant( ...
    conditionTarget(:,1),conditionTarget(:,2),log(conditionReferenceDMF), ...
    'linear','nearest');

parameterTargetInterpolant = cell(10,1);
for parameterId = 1:10
    parameterTargetInterpolant{parameterId} = scatteredInterpolant( ...
        conditionTarget(:,1),conditionTarget(:,2), ...
        parameterTarget(:,parameterId),'linear','nearest');
end

conditionMu = mean(conditionTarget,1);
conditionSigma = std(conditionTarget,0,1);
conditionSigma(conditionSigma<1e-12) = 1;
conditionTargetN = (conditionTarget-conditionMu)./conditionSigma;

assert(all(all(diff(parameterTarget(:,1:5),1,2)>0)), ...
    '训练集经验最低DMF样本中的频率比必须严格递增。');
assert(all(all(parameterTarget(:,6:10)>=dampingRange(1) & ...
    parameterTarget(:,6:10)<=dampingRange(2))), ...
    '训练集经验最低DMF样本中的阻尼比超出训练数据范围。');

empiricalBestTable = array2table([conditionTarget, ...
    empiricalParameterTarget,parameterTarget,empiricalBestDMF, ...
    localExpertPredictedDMF,conditionReferenceDMF, ...
    double(localOptimizationAccepted),empiricalBestTrainingRow], ...
    'VariableNames',{'zeta_p','mu_total', ...
    'empirical_r1','empirical_r2','empirical_r3','empirical_r4','empirical_r5', ...
    'empirical_zeta1','empirical_zeta2','empirical_zeta3', ...
    'empirical_zeta4','empirical_zeta5', ...
    'local_r1','local_r2','local_r3','local_r4','local_r5', ...
    'local_zeta1','local_zeta2','local_zeta3','local_zeta4','local_zeta5', ...
    'training_empirical_best_DMF','local_expert_predicted_DMF', ...
    'global_forward_target_DMF','local_optimization_accepted','training_row'});
writetable(empiricalBestTable,fullfile(outputDir, ...
    'Training_empirical_best_parameter_labels.csv'));
writetable(empiricalBestTable,fullfile(outputDir, ...
    'Conditionwise_local_near_optimal_labels.csv'));
fprintf(['\n已完成%d个工况的独立局部训练并拼接近优标签，', ...
    '其中%d个工况采用了局部探索结果。\n'], ...
    nSeenConditions,sum(localOptimizationAccepted));

%% 8
rng(baseSeed,'twister');
meanTargetDamping = mean(parameterTarget(:,6:10),1);
meanTargetDampingUnit = (meanTargetDamping-dampingRange(1))/ ...
    diff(dampingRange);
meanTargetDampingUnit = min(max(meanTargetDampingUnit,1e-6),1-1e-6);
inverseOutputBias = zeros(10,1,'single');
inverseOutputBias(6:10) = single(log(meanTargetDampingUnit./ ...
    (1-meanTargetDampingUnit)))';
inverseLayers = [ ...
    featureInputLayer(2,'Normalization','none','Name','condition_input')
    fullyConnectedLayer(inverseWidth,'Name','inverse_fc1')
    tanhLayer('Name','inverse_tanh1')
    fullyConnectedLayer(inverseWidth,'Name','inverse_fc2')
    tanhLayer('Name','inverse_tanh2')
    fullyConnectedLayer(10,'Name','inverse_raw_output', ...
    'BiasInitializer',@(sz)reshape(inverseOutputBias,sz))];
inverseNet = dlnetwork(layerGraph(inverseLayers));

%% 9
dlAnchorCondition = dlarray(conditionTargetN','CB');
dlAnchorConditionOriginal = dlarray(conditionTarget','CB');
dlAnchorParameter = dlarray(parameterTarget','CB');
dlAnchorDMF = dlarray(conditionReferenceDMF','CB');
trailingAverage = [];
trailingAverageSquared = [];
inverseIteration = 0;
inverseWarmLoss = nan(inverseWarmEpochs,1);
inverseWarmPerformanceLoss = nan(inverseWarmEpochs,1);
inverseWarmAnchorLoss = nan(inverseWarmEpochs,1);

fprintf(['\n开始阶段A：逐工况局部近优参数监督 + 冻结ResDNN的DMF', ...
    '重构端到端预训练……\n']);
for epochId = 1:inverseWarmEpochs
    inverseIteration = inverseIteration+1;
    [lossValue,gradientValue,performanceLossValue,anchorLossValue] = ...
        dlfeval(@conditionalInverseGradients,inverseNet, ...
        frozenForwardNet,dlAnchorCondition,dlAnchorParameter, ...
        dlAnchorConditionOriginal,dlAnchorDMF,inputMu,inputSigma, ...
        frequencyRange,dampingRange,inverseL2,inverseAnchorWeight, ...
        stageAForwardWeight,stageBForwardWeight,outputMu,outputSigma,1);
    [inverseNet,trailingAverage,trailingAverageSquared] = adamupdate( ...
        inverseNet,gradientValue,trailingAverage,trailingAverageSquared, ...
        inverseIteration,inverseLearnRate);
    inverseWarmLoss(epochId) = double(gather(extractdata(lossValue)));
    inverseWarmPerformanceLoss(epochId) = ...
        double(gather(extractdata(performanceLossValue)));
    inverseWarmAnchorLoss(epochId) = ...
        double(gather(extractdata(anchorLossValue)));
    if epochId==1 || mod(epochId,50)==0 || epochId==inverseWarmEpochs
        fprintf(['阶段A：epoch %d/%d，总损失=%.8g，DMF重构项=%.8g，', ...
            '经验参数项=%.8g。\n'],epochId,inverseWarmEpochs, ...
            inverseWarmLoss(epochId), ...
            inverseWarmPerformanceLoss(epochId), ...
            inverseWarmAnchorLoss(epochId));
    end
end

%% 10
inverseFineLoss = nan(inverseFineEpochs,1);
inversePerformanceLoss = nan(inverseFineEpochs,1);
inverseAnchorLoss = nan(inverseFineEpochs,1);
inverseBestLoss = nan(inverseFineEpochs,1);
stageBAccepted = false(inverseFineEpochs,1);
stageBLearnRateHistory = nan(inverseFineEpochs,1);
conditionLower = conditionRange(1,:);
conditionUpper = conditionRange(2,:);

stageBTrailingAverage = [];
stageBTrailingAverageSquared = [];
stageBIteration = 0;
currentStageBLearnRate = stageBLearnRate;

monitorUnit = nan(inverseConditionCount,2);
for conditionId = 1:2
    monitorUnit(:,conditionId) = ...
        (randperm(inverseConditionCount)'- ...
        rand(inverseConditionCount,1))/inverseConditionCount;
end
monitorCondition = conditionLower+monitorUnit.* ...
    (conditionUpper-conditionLower);
monitorConditionN = (monitorCondition-conditionMu)./conditionSigma;
monitorReferenceDMF = exp(conditionBestLogInterpolant( ...
    monitorCondition(:,1),monitorCondition(:,2)));
monitorTargetParameter = nan(inverseConditionCount,10);
for parameterId = 1:10
    monitorTargetParameter(:,parameterId) = ...
        parameterTargetInterpolant{parameterId}( ...
        monitorCondition(:,1),monitorCondition(:,2));
end
assert(all(isfinite(monitorReferenceDMF)) && all(monitorReferenceDMF>0), ...
    '连续监测工况的训练集经验DMF参考值无效。');

rawMonitorOutput = predict(inverseNet,dlarray(monitorConditionN','CB'));
monitorParameter = double(gather(extractdata( ...
    decodeOrderedMTMD(rawMonitorOutput,frequencyRange,dampingRange))))';
monitorForwardInputN = ([monitorCondition,monitorParameter]-inputMu)./inputSigma;
monitorPredictedN = predict(forwardNet,monitorForwardInputN, ...
    'MiniBatchSize',1024);
bestMonitorPerformance = mean(exp(outputMu+ ...
    outputSigma*monitorPredictedN(:))./monitorReferenceDMF);

parameterWidth = [repmat(diff(frequencyRange),1,5), ...
    repmat(diff(dampingRange),1,5)];
bestMonitorAnchor = mean(((monitorParameter-monitorTargetParameter)./ ...
    parameterWidth).^2,'all');
bestMonitorLoss = inverseAnchorWeight*bestMonitorAnchor+ ...
    stageBForwardWeight*bestMonitorPerformance;
bestInverseNet = inverseNet;

fprintf('\n开始离线阶段B：连续工况局部近优参数曲面学习……\n');
for epochId = 1:inverseFineEpochs
    randomCondition = conditionLower+rand(inverseConditionCount,2).* ...
        (conditionUpper-conditionLower);
    randomConditionN = (randomCondition-conditionMu)./conditionSigma;
    randomReferenceDMF = exp(conditionBestLogInterpolant( ...
        randomCondition(:,1),randomCondition(:,2)));
    randomTargetParameter = nan(inverseConditionCount,10);
    for parameterId = 1:10
        randomTargetParameter(:,parameterId) = ...
            parameterTargetInterpolant{parameterId}( ...
            randomCondition(:,1),randomCondition(:,2));
    end
    assert(all(isfinite(randomReferenceDMF)) && ...
        all(randomReferenceDMF>0), ...
        '阶段B随机工况的训练集经验DMF参考值无效。');
    order = randperm(inverseConditionCount);
    epochLoss = 0;
    epochPerformance = 0;
    epochAnchor = 0;
    batchCounter = 0;
    trialInverseNet = inverseNet;
    trialTrailingAverage = stageBTrailingAverage;
    trialTrailingAverageSquared = stageBTrailingAverageSquared;
    trialStageBIteration = stageBIteration;

    for startId = 1:inverseBatchSize:inverseConditionCount
        batchIndex = order(startId:min(startId+inverseBatchSize-1, ...
            inverseConditionCount));
        dlConditionN = dlarray(randomConditionN(batchIndex,:)','CB');
        dlConditionOriginal = dlarray(randomCondition(batchIndex,:)','CB');
        dlConditionReferenceDMF = dlarray( ...
            randomReferenceDMF(batchIndex)','CB');
        dlConditionTargetParameter = dlarray( ...
            randomTargetParameter(batchIndex,:)','CB');
        trialStageBIteration = trialStageBIteration+1;

        [lossValue,gradientValue,performanceLossValue,anchorLossValue] = ...
            dlfeval(@conditionalInverseGradients,trialInverseNet, ...
            frozenForwardNet,dlConditionN,dlConditionTargetParameter, ...
            dlConditionOriginal,dlConditionReferenceDMF,inputMu,inputSigma, ...
            frequencyRange, ...
            dampingRange,inverseL2,inverseAnchorWeight, ...
            stageAForwardWeight,stageBForwardWeight,outputMu,outputSigma,2);

        [trialInverseNet,trialTrailingAverage, ...
            trialTrailingAverageSquared] = adamupdate( ...
            trialInverseNet,gradientValue,trialTrailingAverage, ...
            trialTrailingAverageSquared,trialStageBIteration, ...
            currentStageBLearnRate);
        epochLoss = epochLoss+double(gather(extractdata(lossValue)));
        epochPerformance = epochPerformance+ ...
            double(gather(extractdata(performanceLossValue)));
        epochAnchor = epochAnchor+double(gather(extractdata(anchorLossValue)));
        batchCounter = batchCounter+1;
    end

    rawMonitorOutput = predict(trialInverseNet, ...
        dlarray(monitorConditionN','CB'));
    monitorParameter = double(gather(extractdata( ...
        decodeOrderedMTMD(rawMonitorOutput, ...
        frequencyRange,dampingRange))))';
    monitorForwardInputN = ([monitorCondition,monitorParameter]- ...
        inputMu)./inputSigma;
    monitorPredictedN = predict(forwardNet,monitorForwardInputN, ...
        'MiniBatchSize',1024);
    monitorPerformance = mean(exp(outputMu+ ...
        outputSigma*monitorPredictedN(:))./monitorReferenceDMF);

    monitorAnchor = mean(((monitorParameter-monitorTargetParameter)./ ...
        parameterWidth).^2,'all');
    monitorLoss = inverseAnchorWeight*monitorAnchor+ ...
        stageBForwardWeight*monitorPerformance;

    improvementLimit = stageBImprovementTolerance*max(1,abs(bestMonitorLoss));
    if monitorLoss<bestMonitorLoss-improvementLimit
        inverseNet = trialInverseNet;
        stageBTrailingAverage = trialTrailingAverage;
        stageBTrailingAverageSquared = trialTrailingAverageSquared;
        stageBIteration = trialStageBIteration;
        bestInverseNet = inverseNet;
        bestMonitorLoss = monitorLoss;
        bestMonitorPerformance = monitorPerformance;
        bestMonitorAnchor = monitorAnchor;
        stageBAccepted(epochId) = true;
        currentStageBLearnRate = min(stageBLearnRate, ...
            1.02*currentStageBLearnRate);
    else

        currentStageBLearnRate = max(stageBMinLearnRate, ...
            0.5*currentStageBLearnRate);
    end

    inverseFineLoss(epochId) = monitorLoss;
    inversePerformanceLoss(epochId) = monitorPerformance;
    inverseAnchorLoss(epochId) = monitorAnchor;
    inverseBestLoss(epochId) = bestMonitorLoss;
    stageBLearnRateHistory(epochId) = currentStageBLearnRate;
    if epochId==1 || mod(epochId,50)==0 || epochId==inverseFineEpochs
        fprintf(['阶段B：epoch %d/%d，候选损失=%.8g，最佳损失=%.8g，', ...
            '性能项=%.8g，锚定项=%.8g，接受=%d，lr=%.3g。\n'], ...
            epochId,inverseFineEpochs,inverseFineLoss(epochId), ...
            inverseBestLoss(epochId),inversePerformanceLoss(epochId), ...
            inverseAnchorLoss(epochId),stageBAccepted(epochId), ...
            currentStageBLearnRate);
    end
end
inverseNet = bestInverseNet;
stageBHistoryTable = table((1:inverseFineEpochs)',inverseFineLoss, ...
    inverseBestLoss,inversePerformanceLoss,inverseAnchorLoss, ...
    stageBAccepted,stageBLearnRateHistory, ...
    'VariableNames',{'Epoch','CandidateLoss','BestAcceptedLoss', ...
    'PerformanceLoss','AnchorLoss','Accepted','LearningRate'});
writetable(stageBHistoryTable,fullfile(outputDir, ...
    'Conditional_inverse_stage_B_history.csv'));
fprintf('阶段B共接受%d/%d个epoch，最终最佳监测损失=%.8g。\n', ...
    sum(stageBAccepted),inverseFineEpochs,bestMonitorLoss);

%% 11
rawAnchorOutput = predict(inverseNet,dlAnchorCondition);
anchorPredictionDL = decodeOrderedMTMD( ...
    rawAnchorOutput,frequencyRange,dampingRange);
anchorPrediction = double(gather(extractdata(anchorPredictionDL)))';
anchorError = anchorPrediction-parameterTarget;
inverseLambdaMAE = mean(abs(anchorError(:,1:5)),'all');
inverseZetaMAE = mean(abs(anchorError(:,6:10)),'all');

anchorFullInput = [conditionTarget,anchorPrediction];
anchorFullInputN = (anchorFullInput-inputMu)./inputSigma;
anchorPredictedN = predict(forwardNet,anchorFullInputN,'MiniBatchSize',1024);
anchorPredictedDMF = exp(outputMu+outputSigma*anchorPredictedN(:));

inverseAnchorTable = array2table([conditionTarget,parameterTarget, ...
    anchorPrediction,empiricalBestDMF,conditionReferenceDMF, ...
    anchorPredictedDMF], ...
    'VariableNames',{'zeta_p','mu_total', ...
    'target_r1','target_r2','target_r3','target_r4','target_r5', ...
    'target_zeta1','target_zeta2','target_zeta3','target_zeta4','target_zeta5', ...
    'pred_r1','pred_r2','pred_r3','pred_r4','pred_r5', ...
    'pred_zeta1','pred_zeta2','pred_zeta3','pred_zeta4','pred_zeta5', ...
    'training_empirical_best_DMF','local_target_reference_DMF', ...
    'forward_predicted_DMF'});
writetable(inverseAnchorTable, ...
    fullfile(outputDir,'Conditional_inverse_anchor_evaluation.csv'));
fprintf(['\n逆向网络对训练集经验最低DMF标签的评价：', ...
    'lambda MAE=%.8g，zeta MAE=%.8g。\n'], ...
    inverseLambdaMAE,inverseZetaMAE);

figure('Color','w','Position',[100 100 1100 430]);
subplot(1,2,1)
semilogy(1:inverseWarmEpochs,max(inverseWarmLoss,eps), ...
    'LineWidth',1.5,'Color',[0.20 0.45 0.75]);
xlabel('Epoch'); ylabel('Loss'); title('Stage A端到端预训练'); grid on; box on
subplot(1,2,2)
semilogy(1:inverseFineEpochs,max(inverseFineLoss,eps), ...
    'LineWidth',1.5,'Color',[0.15 0.60 0.45]); hold on
semilogy(1:inverseFineEpochs,max(inverseBestLoss,eps), ...
    'LineWidth',1.6,'Color',[0.20 0.45 0.75]);
semilogy(1:inverseFineEpochs,max(inverseAnchorLoss,eps), ...
    'LineWidth',1.2,'Color',[0.85 0.33 0.10]);
xlabel('Epoch'); ylabel('Loss'); title('Stage B参数曲面学习');
legend('候选总损失','已接受最佳损失','标签锚定损失', ...
    'Location','best'); grid on; box on
exportgraphics(gcf,fullfile(outputDir,'Conditional_inverse_training_loss.png'), ...
    'Resolution',300);

%% 12
demoZetaP = 0.02;
demoMuTotal = 0.01;
demoCondition = [demoZetaP,demoMuTotal];
demoConditionN = (demoCondition-conditionMu)./conditionSigma;
rawDemoOutput = predict(inverseNet,dlarray(demoConditionN','CB'));
demoInitialParameterDL = decodeOrderedMTMD( ...
    rawDemoOutput,frequencyRange,dampingRange);
demoInitialParameter = double(gather(extractdata( ...
    demoInitialParameterDL)))';

conditionDistance = sqrt(sum(((conditionTarget-demoCondition)./ ...
    conditionSigma).^2,2));
[sortedConditionDistance,neighborOrder] = sort(conditionDistance,'ascend');
actualNeighborCount = min(queryNeighborCount,nSeenConditions);
neighborIndex = neighborOrder(1:actualNeighborCount);
neighborWeight = 1./max(sortedConditionDistance(1:actualNeighborCount),1e-12);
neighborWeight = neighborWeight/sum(neighborWeight);
queryParameterLower = neighborWeight'* ...
    localParameterLowerLibrary(neighborIndex,:);
queryParameterUpper = neighborWeight'* ...
    localParameterUpperLibrary(neighborIndex,:);
queryParameterSpan = max(queryParameterUpper-queryParameterLower,1e-12);
queryLabelCenter = neighborWeight'*parameterTarget(neighborIndex,:);

demoInitialParameter = min(max(demoInitialParameter, ...
    queryParameterLower),queryParameterUpper);
demoInitialParameter(1:5) = sort(demoInitialParameter(1:5),'ascend');
if any(diff(demoInitialParameter(1:5))<=0)
    demoInitialParameter(1:5) = queryLabelCenter(1:5);
end
initialQueryUnit = (demoInitialParameter-queryParameterLower)./ ...
    queryParameterSpan;
initialQueryUnit = min(max(initialQueryUnit,1e-6),1-1e-6);

demoInitialForwardInputN = ([demoCondition,demoInitialParameter]- ...
    inputMu)./inputSigma;
demoInitialPredictedN = predict(forwardNet,demoInitialForwardInputN);
demoInitialPredictedDMF = double(gather(exp(outputMu+ ...
    outputSigma*demoInitialPredictedN)));

dlQueryUnit = dlarray(initialQueryUnit','CB');
dlQueryCondition = dlarray(demoCondition','CB');
dlQueryLower = dlarray(queryParameterLower','CB');
dlQuerySpan = dlarray(queryParameterSpan','CB');
dlInitialQueryUnit = dlarray(initialQueryUnit','CB');
queryFirstMoment = zeros(10,1);
querySecondMoment = zeros(10,1);
queryBestLoss = inf;
queryBestUnit = initialQueryUnit';
queryLossHistory = nan(localSearchEpochs,1);

for queryEpoch = 1:localSearchEpochs
    currentQueryUnit = double(gather(extractdata(dlQueryUnit)));
    [queryLoss,queryGradient] = dlfeval(@localParameterGradients, ...
        frozenForwardNet,dlQueryUnit,dlQueryCondition,dlQueryLower, ...
        dlQuerySpan,dlInitialQueryUnit,inputMu,inputSigma,outputMu, ...
        outputSigma,demoInitialPredictedDMF,localSearchAnchorWeight);
    queryLossValue = double(gather(extractdata(queryLoss)));
    queryLossHistory(queryEpoch) = queryLossValue;
    if queryLossValue<queryBestLoss
        queryBestLoss = queryLossValue;
        queryBestUnit = currentQueryUnit;
    end

    queryGradientData = double(gather(extractdata(queryGradient)));
    queryFirstMoment = 0.9*queryFirstMoment+0.1*queryGradientData;
    querySecondMoment = 0.999*querySecondMoment+ ...
        0.001*(queryGradientData.^2);
    queryCorrectedFirst = queryFirstMoment/(1-0.9^queryEpoch);
    queryCorrectedSecond = querySecondMoment/(1-0.999^queryEpoch);
    nextQueryUnit = currentQueryUnit-localSearchLearnRate* ...
        queryCorrectedFirst./(sqrt(queryCorrectedSecond)+1e-8);
    nextQueryUnit = min(max(nextQueryUnit,1e-6),1-1e-6);

    queryParameter = queryParameterLower'+ ...
        queryParameterSpan'.*nextQueryUnit;
    queryParameter(1:5) = sort(queryParameter(1:5),'ascend');
    queryParameter = min(max(queryParameter,queryParameterLower'), ...
        queryParameterUpper');
    if any(diff(queryParameter(1:5))<=0)
        queryParameter(1:5) = queryLabelCenter(1:5)';
    end
    nextQueryUnit = (queryParameter-queryParameterLower')./ ...
        queryParameterSpan';
    dlQueryUnit = dlarray(min(max(nextQueryUnit,1e-6),1-1e-6),'CB');
end

demoParameter = (queryParameterLower'+ ...
    queryParameterSpan'.*queryBestUnit)';
demoParameter(1:5) = sort(demoParameter(1:5),'ascend');
demoParameter = min(max(demoParameter,queryParameterLower), ...
    queryParameterUpper);
if any(diff(demoParameter(1:5))<=0)
    demoParameter(1:5) = queryLabelCenter(1:5);
end
demoForwardInput = [demoCondition,demoParameter];
demoForwardInputN = (demoForwardInput-inputMu)./inputSigma;
demoPredictedN = predict(forwardNet,demoForwardInputN);
demoPredictedDMF = double(gather(exp(outputMu+ ...
    outputSigma*demoPredictedN)));

demoTable = array2table([demoCondition,demoParameter,demoPredictedDMF], ...
    'VariableNames',{'zeta_p','mu_total','r1','r2','r3','r4','r5', ...
    'zeta1','zeta2','zeta3','zeta4','zeta5','predicted_DMF'});
writetable(demoTable,fullfile(outputDir,'Unseen_condition_demo.csv'));
writetable(table((1:localSearchEpochs)',queryLossHistory, ...
    'VariableNames',{'Iteration','LocalObjective'}),fullfile(outputDir, ...
    'Unseen_condition_local_search_history.csv'));
fprintf(['\n当前工况局部反向搜索：zeta_p=%.4f，mu=%.4f，', ...
    '初始预测DMF=%.8g，局部搜索后DMF=%.8g。\n'], ...
    demoZetaP,demoMuTotal,demoInitialPredictedDMF,demoPredictedDMF);
disp(demoTable)

%% 13
% 即使临时注释SHAP计算，也保证模型保存所需变量存在。
if ~exist('featureNames','var')
    featureNames = {'zeta_p','mu','lambda1','lambda2','lambda3', ...
        'lambda4','lambda5','zeta1','zeta2','zeta3','zeta4','zeta5'};
end
if ~exist('importanceTable','var'), importanceTable = table(); end
if ~exist('shapTable','var'), shapTable = table(); end

freezeDifference = 0;
for parameterId = 1:height(frozenForwardNet.Learnables)
    differenceValue = abs(double(gather(extractdata( ...
        frozenForwardNet.Learnables.Value{parameterId}- ...
        frozenForwardSnapshot{parameterId}))));
    freezeDifference = max(freezeDifference,max(differenceValue(:)));
end
assert(freezeDifference==0,'正向ResDNN在逆向训练期间发生变化。');

conditionalModel.forwardNet = forwardNet;
conditionalModel.inverseNet = inverseNet;
conditionalModel.inputMu = inputMu;
conditionalModel.inputSigma = inputSigma;
conditionalModel.outputMu = outputMu;
conditionalModel.outputSigma = outputSigma;
conditionalModel.conditionMu = conditionMu;
conditionalModel.conditionSigma = conditionSigma;
conditionalModel.conditionRange = conditionRange;
conditionalModel.frequencyRange = frequencyRange;
conditionalModel.dampingRange = dampingRange;
conditionalModel.featureNames = featureNames;
conditionalModel.baseSeed = baseSeed;
conditionalModel.inputDimension = 12;
conditionalModel.inverseInputDimension = 2;
conditionalModel.outputDimension = 10;
conditionalModel.trainingRatios = [trainRatio,valRatio,testRatio];
conditionalModel.forwardMetrics = metricsTable;
conditionalModel.inverseLambdaMAE = inverseLambdaMAE;
conditionalModel.inverseZetaMAE = inverseZetaMAE;
conditionalModel.forwardFrozenDifference = freezeDifference;
conditionalModel.frequencyOrderingConstraint = 'strict_ascending';
conditionalModel.minimumFrequencySpacing = 0;
conditionalModel.dampingConstraint = ...
    'independent_bounded_sigmoid_without_order_or_spacing';
conditionalModel.inverseAnchorWeight = inverseAnchorWeight;
conditionalModel.stageAForwardWeight = stageAForwardWeight;
conditionalModel.anchorSource = ...
    ['per-condition local forward fine-tuning and elite-range search, ', ...
    'using training split only'];
conditionalModel.localForwardEpochs = localForwardEpochs;
conditionalModel.localSearchEpochs = localSearchEpochs;
conditionalModel.localEliteFraction = localEliteFraction;
conditionalModel.localOptimizationAccepted = localOptimizationAccepted;
conditionalModel.conditionTarget = conditionTarget;
conditionalModel.parameterTarget = parameterTarget;
conditionalModel.localParameterLowerLibrary = localParameterLowerLibrary;
conditionalModel.localParameterUpperLibrary = localParameterUpperLibrary;
conditionalModel.queryNeighborCount = queryNeighborCount;
conditionalModel.querySearchEpochs = localSearchEpochs;
conditionalModel.querySearchLearnRate = localSearchLearnRate;
conditionalModel.queryAnchorWeight = localSearchAnchorWeight;
conditionalModel.stageBLearnRate = stageBLearnRate;
conditionalModel.stageBMinLearnRate = stageBMinLearnRate;
conditionalModel.stageBForwardWeight = stageBForwardWeight;
conditionalModel.stageBAcceptedEpochs = find(stageBAccepted);
conditionalModel.stageBBestMonitorLoss = bestMonitorLoss;
conditionalModel.stageBBestPerformanceLoss = bestMonitorPerformance;
conditionalModel.stageBBestAnchorLoss = bestMonitorAnchor;
conditionalModel.stageBPerformanceObjective = ...
    'offline supervised fitting of interpolated per-condition local parameter labels';
conditionalModel.lowDMFAugmentation = ...
    'lowest fraction selected independently within every training condition';
conditionalModel.statement = ['Conditional inverse network maps structural ', ...
    'damping ratio and total mass ratio directly to frequency-ordered 5-MTMD ', ...
    'parameter pairs. Damping ratios are independent bounded outputs without ', ...
    'ordering, increments, or minimum-spacing constraints. Each seen condition ', ...
    'is first trained and searched independently inside its training-data elite ', ...
    'range. The resulting local near-optimal labels are concatenated for Stage A. ', ...
    'Offline Stage B only learns the continuous local-label parameter surface ', ...
    'and performs no multi-condition DMF optimization. At deployment, the ', ...
    'inverse network supplies an initial design and only that query condition ', ...
    'is locally refined through the frozen forward surrogate. No ', ...
    'external numerical-optimum parameter library is read during training. ', ...
    'Deployment uses only the trained inverse and forward surrogate networks; ', ...
    'no physical model or analytical DMF function is called.'];

totalElapsed = toc(totalTimer);
modelFile = fullfile(outputDir,'MTMD_conditional_tandem_model.mat');
save(modelFile,'conditionalModel','forwardInfo','inverseWarmLoss', ...
    'forwardLossHistoryTable','trainingLossByEpoch', ...
    'validationLossByEpoch', ...
    'inverseWarmPerformanceLoss','inverseWarmAnchorLoss', ...
    'inverseFineLoss','inversePerformanceLoss','inverseAnchorLoss', ...
    'inverseBestLoss','stageBAccepted','stageBLearnRateHistory', ...
    'stageBHistoryTable','empiricalBestTable','importanceTable','shapTable', ...
    'inverseAnchorTable','localOptimizationAccepted', ...
    'conditionReferenceDMF','-v7.3');

fprintf('\n训练结束：正向训练累计%.3f min，总用时%.3f min。\n', ...
    forwardElapsed/60,totalElapsed/60);
fprintf('部署模型：%s\n',modelFile);
fprintf('训练集经验最低DMF标签：%s\n',fullfile(outputDir, ...
    'Training_empirical_best_parameter_labels.csv'));












