# LIBRARIES:
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


# loading the data
df = pd.read_csv('loan_approval_dataset.csv')
print("the data loaded succesfully!!")
print("-"*150)
print("the data:\n", df)
print("-"*150)
print("Data describe:\n", df.describe())
print("data shape: ", df.shape)
print('Columns: ', df.columns)

# DATA PREPROCESSING:
missing_val = df.isnull().sum()
print("="*150)
print("Total missing value: ", df.isnull().sum().sum())
print("Total missing value: ", missing_val)

print("="*150)
duplcate_vals = df.duplicated().sum()
print("\nduplicate values present: ", duplcate_vals)

print("="*150)
df['education_label'] = df['education'].map({'Not Graduate':0, 'Graduate':1})
df['self_employeed_label'] = df[' self_employed'].map({'No':0, 'Yes':1})
df['loan_label'] = df[' loan_status'].map({' Rejected':0, ' Approved':1})

# DATA VISUALIZATION:
# income vs loan status
approved = df[df[' loan_status']==' Approved'][' income_annum']
rejected = df[df[' loan_status']==' Rejected'][' income_annum']

plt.hist([approved, rejected], bins=20, color=['green','red'], label=['Approved','Rejected'], alpha=0.7)
plt.title('Income Distribution by Loan Status')
plt.xlabel('Income (annum)')
plt.ylabel('Number of Applicants')
plt.legend(loc='upper right', fontsize=8)
plt.savefig("income_distribution.png")
plt.close()

# Education vs Loan Status
edu_loan = pd.crosstab(df['education'], df[' loan_status'])
for edu in edu_loan.index:
    plt.pie(
        edu_loan.loc[edu],
        labels = ['Rejected', 'Approved'],
        autopct='%1.1f%%',
        startangle=90,
        colors = ['red', 'green']
    )
    plt.title(f"Loan Status Distribution for{edu}")
    plt.savefig("education_loan_status.png")
    plt.close()

# No of Dependents vs Loan Status
dep_loan = pd.crosstab(df[' no_of_dependents'], df[' loan_status'])
dep_loan.plot(kind='bar', color= ['skyblue', 'green'], edgecolor = 'black')
plt.title("No of Dependents vs Loan Staus")
plt.xlabel("No of Dependents")
plt.ylabel("loan status")
plt.legend(loc='upper right', fontsize=8)
plt.savefig("no_of_dependents_loan_status.png")
plt.close()

# self employed vs loan status
self_loan = pd.crosstab(df[' self_employed'], df[' loan_status'])
self_loan.plot(kind='bar', color= ['skyblue', 'green'], edgecolor = 'black')
plt.title("Self Employment vs Loan Staus")
plt.xlabel("Self Employment")
plt.ylabel("Loan Status")
plt.legend(loc='upper right', fontsize=8)
plt.savefig("self_employment_loan_status.png")
plt.close()

# cibil_score vs loan status
cibil_loan = df.groupby(by = ' loan_status')[' cibil_score'].mean()
x = cibil_loan.index
y = cibil_loan.values
plt.bar(x, y, color= ['red', 'green'], edgecolor = 'black', width=0.3)
plt.title('cibil_score vs loan status')
plt.xlabel('loan status')
plt.ylabel('cibil score')
plt.savefig("cibil_score_loan_status.png")
plt.close()


# model spliting into train_test_split:
print("="*150)

x = df[[' no_of_dependents', 'education_label', 'self_employeed_label',
       ' income_annum', ' loan_amount', ' loan_term', ' cibil_score',
       ' residential_assets_value', ' commercial_assets_value',
       ' luxury_assets_value', ' bank_asset_value']]

y = df['loan_label']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print("Model splited into train test split succesfully!!")

# model selection:
print('='*150)
model = DecisionTreeClassifier(class_weight='balanced', max_depth=6,  random_state=42)
model.fit(x_train, y_train)
print("Model Trained succesfully!!")
print('='*150)


# USER INPUT:
st.markdown("""
            <h1 style='color:orange; text-align:center; margin-bottom:0;'>LOAN APPROVAL SYSTEM</h1>
            <h3 style='color:skyblue; text-align:center; margin-top:0;'>(DECISION TREE CLASSIFIER)</h3>
            """,unsafe_allow_html=True)

st.markdown("<h5 style='color:red; margin-bottom:0; margin-top:20px;'>Loan Approval Application Form</h5>", unsafe_allow_html=True)
st.markdown("<h6 style='color:lightgreen; margin-top:2px;'>Enter the following details to check  loan approval status</h6>", unsafe_allow_html=True)
with st.form("loan_approval_form"):
       options = [str(i) for i in range(7)]
       no_of_dependents = st.selectbox("Number of Dependents of the Applicant:", options)

       ed_options = ['Graduate', 'Not Graduate']
       education = st.radio("Education of the Applicant: ", ed_options)

       self_employed_options = [' Yes', ' No']
       self_employed = st.radio("Is the Applicant Self Employed?: ", self_employed_options)

       income_annum = st.number_input("Annual Income of the Applicant: ",  min_value=0, step=1)
       loan_amount = st.number_input("Enter the Loan Amount: ",  min_value=0, step=1, max_value=40000000)
       loan_term = st.slider("Enter Loan Term in Years: ",  min_value=0, step=1, max_value=20)
       cibil_score = st.number_input("Enter CIBIL Score: ",  min_value=0, step=1, max_value=900)
       st.markdown("---")
       st.markdown("<h4 style='color:pink; text-align:left;'>Assest Valuation(₹)</h4>", unsafe_allow_html=True)
       residential_assets_value = st.number_input("Residential Assets Value (₹): ",  min_value=0, step=100000, value=30000000)
       commercial_assets_value = st.number_input("Commercial Assets Value (₹): ",  min_value=0, step=100000, value=20000000)
       luxury_assets_value = st.number_input("Luxury Assets Value (₹): ",  min_value=0, step=100000, value=40000000)
       bank_asset_value = st.number_input("Bank Assets Value (₹): ",  min_value=0, step=100000, value=20000000)
       submitted = st.form_submit_button("submit", type='primary')

if submitted:
       user = pd.DataFrame ([{
       ' no_of_dependents' : int(no_of_dependents),
       'education_label' : 1 if education == 'Graduate' else 0,
       'self_employeed_label' : 1 if self_employed == ' Yes' else 0,
       ' income_annum' :  int(income_annum),
       ' loan_amount' : int(loan_amount),
       ' loan_term' :int(loan_term),
       ' cibil_score' : int(cibil_score),
       ' residential_assets_value' : int(residential_assets_value),
       ' commercial_assets_value' : int(commercial_assets_value),
       ' luxury_assets_value' : int(luxury_assets_value),
       ' bank_asset_value' : int(bank_asset_value)
       }])


       user_input = user[[' no_of_dependents', 'education_label', 'self_employeed_label',' income_annum', ' loan_amount', ' loan_term', ' cibil_score',' residential_assets_value', ' commercial_assets_value',' luxury_assets_value', ' bank_asset_value']]
       
       # user predictions:
       user_pred = model.predict(user_input)
       print("user Prediction: ", 'Rejected' if user_pred[0] == 0 else 'Approved')
       result = 'Rejected' if user_pred[0] == 0 else 'Approved'
       if result == 'Rejected':
              st.error("Sorry,  loan is Rejected❌. Please try again later.")
       else:
              st.balloons()
              st.success(f"Congratulations!!  loan is {result} 🎉🎉")


       # model predictions:
       model_pred = model.predict(x_test)

       # interpretations:
       print('='*150)
       cm = confusion_matrix(y_test, model_pred)
       acc = accuracy_score(y_test, model_pred)
       psc = precision_score(y_test, model_pred)
       rsc = recall_score(y_test, model_pred)
       f_score = f1_score(y_test, model_pred)
       ras = roc_auc_score(y_test, model_pred)

       # metrics:
       col1, col2, col3 = st.columns(3)
       col1.metric("Accuracy Score: ", f"{round(acc*100,2)}%")
       col2.metric("Precision Score: ", round(psc,2))
       col3.metric("Recall Score: ", round(rsc, 2))

       col4, col5, col6 = st.columns(3)
       col4.metric("F1 Score: ", round(f_score,2))
       col5.metric("ROC AUC Score: ", round(ras, 2))
       st.write("Confusion Metrix: ", cm)