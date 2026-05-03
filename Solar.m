% Demo 1: Solar production forecasting (Regression Ensemble)
T = readtable("C:\Users\MSI\Documents\Data\solar_daily_data.csv");
% Expected columns: irradiance_wm2, temp_c, wind_ms, dust_index, energy_kwh

X = T{:, {'irradiance_wm2','temp_c','wind_ms','dust_index'}};
Y = T.energy_kwh;

cv = cvpartition(height(T),'HoldOut',0.2);
Xtrain = X(training(cv),:);   Ytrain = Y(training(cv),:);
Xtest  = X(test(cv),:);       Ytest  = Y(test(cv),:);

% Bagged trees = similar to RandomForestRegressor
Mdl = fitrensemble(Xtrain, Ytrain, ...
    'Method','Bag','NumLearningCycles',300,'Learners','Tree');

Ypred = predict(Mdl, Xtest);

MAE = mean(abs(Ytest - Ypred));
fprintf("MAE (kWh): %.2f\n", MAE);

% Optional: plot actual vs predicted
figure; scatter(Ytest, Ypred, 'filled'); grid on;
xlabel("Actual Energy (kWh)"); ylabel("Predicted Energy (kWh)");
title("Production Forecasting: Actual vs Predicted");
