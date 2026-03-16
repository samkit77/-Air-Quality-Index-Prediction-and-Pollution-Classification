import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
from sklearn.metrics import accuracy_score

df=pd.read_csv('data.csv',encoding='unicode_escape')

df=df.drop(['agency'],axis=1)
df=df.drop(['rspm'],axis=1)
df=df.drop(['stn_code'],axis=1)
df=df.drop(['date'],axis=1)
df=df.drop(['sampling_date'],axis=1)
df=df.drop(['location_monitoring_station'],axis=1)

df['location']=df['location'].fillna(df['location'].mode()[0])
df['type']=df['type'].fillna(df['type'].mode()[0])
df.fillna(0, inplace=True)

def cal_SOi(so2):
    si=0
    if (so2<=40):
     si= so2*(50/40)
    elif (so2>40 and so2<=80):
     si= 50+(so2-40)*(50/40)
    elif (so2>80 and so2<=380):
     si= 100+(so2-80)*(100/300)
    elif (so2>380 and so2<=800):
     si= 200+(so2-380)*(100/420)
    elif (so2>800 and so2<=1600):
     si= 300+(so2-800)*(100/800)
    elif (so2>1600):
     si= 400+(so2-1600)*(100/800)
    return si
df['SOi']=df['so2'].apply(cal_SOi)

def cal_Noi(no2):
    ni=0
    if(no2<=40):
     ni= no2*50/40
    elif(no2>40 and no2<=80):
     ni= 50+(no2-40)*(50/40)
    elif(no2>80 and no2<=180):
     ni= 100+(no2-80)*(100/100)
    elif(no2>180 and no2<=280):
     ni= 200+(no2-180)*(100/100)
    elif(no2>280 and no2<=400):
     ni= 300+(no2-280)*(100/120)
    else:
     ni= 400+(no2-400)*(100/120)
    return ni
df['Noi']=df['no2'].apply(cal_Noi)

def cal_SPMi(spm):
    spi=0
    if(spm<=50):
     spi=spm*50/50
    elif(spm>50 and spm<=100):
     spi=50+(spm-50)*(50/50)
    elif(spm>100 and spm<=250):
     spi= 100+(spm-100)*(100/150)
    elif(spm>250 and spm<=350):
     spi=200+(spm-250)*(100/100)
    elif(spm>350 and spm<=430):
     spi=300+(spm-350)*(100/80)
    else:
     spi=400+(spm-430)*(100/430)
    return spi

df['SPMi']=df['spm'].apply(cal_SPMi)


def cal_aqi(si, ni,spmi):
    return max(si, ni,spmi)

df['AQI'] = df.apply(lambda x: cal_aqi(x['SOi'], x['Noi'], x['SPMi']), axis=1)

def AQI_Range(x):
    if x<=50:
        return "Good"
    elif x>50 and x<=100:
        return "Moderate"
    elif x>100 and x<=200:
        return "Poor"
    elif x>200 and x<=300:
        return "Unhealthy"
    elif x>300 and x<=400:
        return "Very unhealthy"
    elif x>400:
        return "Hazardous"

df['AQI_Range'] = df['AQI'] .apply(AQI_Range)

X=df[['SOi','Noi','SPMi']]
Y=df['AQI']

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=70)

model=LinearRegression()
model.fit(X_train,Y_train)

train_pred=model.predict(X_train)
test_pred=model.predict(X_test)

RMSE_train=(np.sqrt(metrics.mean_squared_error(Y_train,train_pred)))
RMSE_test=(np.sqrt(metrics.mean_squared_error(Y_test,test_pred)))
print("RMSE TrainingData = ",str(RMSE_train))
print("RMSE TestData = ",str(RMSE_test))
print('-'*50)
print('RSquared value on train:',model.score(X_train, Y_train))
print('RSquared value on test:',model.score(X_test, Y_test))

DT=DecisionTreeRegressor()
DT.fit(X_train,Y_train)

train_preds=DT.predict(X_train)
test_preds=DT.predict(X_test)

RMSE_train=(np.sqrt(metrics.mean_squared_error(Y_train,train_preds)))
RMSE_test=(np.sqrt(metrics.mean_squared_error(Y_test,test_preds)))
print("RMSE TrainingData = ",str(RMSE_train))
print("RMSE TestData = ",str(RMSE_test))
print('-'*50)
print('RSquared value on train:',DT.score(X_train, Y_train))
print('RSquared value on test:',DT.score(X_test, Y_test))

RF_reg=RandomForestRegressor().fit(X_train,Y_train)

train_preds1=RF_reg.predict(X_train)
test_preds1=RF_reg.predict(X_test)

RMSE_train=(np.sqrt(metrics.mean_squared_error(Y_train,train_preds1)))
RMSE_test=(np.sqrt(metrics.mean_squared_error(Y_test,test_preds1)))
print("RMSE TrainingData = ",str(RMSE_train))
print("RMSE TestData = ",str(RMSE_test))
print('-'*50)
print('RSquared value on train:',RF_reg.score(X_train, Y_train))
print('RSquared value on test:',RF_reg.score(X_test, Y_test))

X2 = df[['SOi','Noi','SPMi']]
Y2 = df['AQI_Range']

X_train2, X_test2, Y_train2, Y_test2 = train_test_split(X2, Y2, test_size=0.33, random_state=70)

log_reg = LogisticRegression().fit(X_train2, Y_train2)
train_preds2 = log_reg.predict(X_train2)
print("Model accuracy on train is: ", accuracy_score(Y_train2, train_preds2))
test_preds2 = log_reg.predict(X_test2)
print("Model accuracy on test is: ", accuracy_score(Y_test2, test_preds2))
print('-'*50)

DT2 = DecisionTreeClassifier().fit(X_train2,Y_train2)
train_preds3 = DT2.predict(X_train2)
print("Model accuracy on train is: ", accuracy_score(Y_train2, train_preds3))
test_preds3 = DT2.predict(X_test2)
print("Model accuracy on test is: ", accuracy_score(Y_test2, test_preds3))
print('-'*50)
print('KappaScore is: ', metrics.cohen_kappa_score(Y_test2,test_preds3))

RF_clf=RandomForestClassifier().fit(X_train2,Y_train2)
train_preds4 = RF_clf.predict(X_train2)
print("Model accuracy on train is: ", accuracy_score(Y_train2, train_preds4))
test_preds4 = RF_clf.predict(X_test2)
print("Model accuracy on test is: ", accuracy_score(Y_test2, test_preds4))
print('-'*50)
print('KappaScore is: ', metrics.cohen_kappa_score(Y_test2,test_preds4))

KNN = KNeighborsClassifier().fit(X_train2,Y_train2)
train_preds5 = KNN.predict(X_train2)
print("Model accuracy on train is: ", accuracy_score(Y_train2, train_preds5))
test_preds5 = KNN.predict(X_test2)
print("Model accuracy on test is: ", accuracy_score(Y_test2, test_preds5))
print('-'*50)
print('KappaScore is: ', metrics.cohen_kappa_score(Y_test2,test_preds5))


with open("models/RF_classifier.pkl", "wb") as f1:
    pickle.dump(RF_clf, f1)

with open("models/RF_regressor.pkl", "wb") as f2:
    pickle.dump(RF_reg, f2)

print("Models saved successfully.")