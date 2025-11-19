import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="HR Attrition Expert System", page_icon="📊", layout="wide")

# --- 1. DATA LOADING & PREPROCESSING ---
@st.cache_data
def load_data():
    try:
        # Ensure the CSV file name matches exactly what you have in your folder
        df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    except FileNotFoundError:
        st.error("Dataset not found! Please make sure 'WA_Fn-UseC_-HR-Employee-Attrition.csv' is in the same folder as this script.")
        return None
    
    # Drop irrelevant columns
    drop_cols = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], axis=1)
    return df

raw_df = load_data()

if raw_df is not None:
    # Prepare data for Machine Learning
    df_encoded = raw_df.copy()
    label_encoders = {}
    cat_cols = df_encoded.select_dtypes(include=['object']).columns
    
    for col in cat_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        label_encoders[col] = le

    target = 'Attrition'
    X = df_encoded.drop(target, axis=1)
    y = df_encoded[target]

    # Train Model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # --- 2. SIDEBAR FILTERS ---
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=100)
    st.sidebar.title("HR Analytics Dashboard")
    st.sidebar.write("Filter the data to analyze specific groups.")
    
    dept_filter = st.sidebar.multiselect("Department", options=raw_df['Department'].unique(), default=raw_df['Department'].unique())
    role_filter = st.sidebar.multiselect("Job Role", options=raw_df['JobRole'].unique(), default=raw_df['JobRole'].unique())
    gender_filter = st.sidebar.multiselect("Gender", options=raw_df['Gender'].unique(), default=raw_df['Gender'].unique())

    # Apply filters
    filtered_df = raw_df[
        (raw_df['Department'].isin(dept_filter)) &
        (raw_df['JobRole'].isin(role_filter)) &
        (raw_df['Gender'].isin(gender_filter))
    ]

    # --- 3. DASHBOARD ---
    st.title(" HR Attrition Risk & Intervention Dashboard")
    st.markdown(f"**Model Accuracy:** `{accuracy:.1%}` | **Data Source:** IBM HR Analytics Dataset")

    tab1, tab2, tab3 = st.tabs(["Executive Overview", " Deep Dive Analytics", " Prescriptive Engine (AI)"])

    # --- TAB 1: EXECUTIVE OVERVIEW ---
    with tab1:
        # Top Row Metrics
        col1, col2, col3, col4 = st.columns(4)
        total_emp = len(filtered_df)
        attrition_yes = len(filtered_df[filtered_df['Attrition'] == 'Yes'])
        attrition_rate = (attrition_yes / total_emp) * 100 if total_emp > 0 else 0
        
        col1.metric("Total Employees", total_emp)
        col2.metric("Attrition Rate", f"{attrition_rate:.1f}%", delta_color="inverse")
        col3.metric("Avg Tenure (Years)", f"{filtered_df['YearsAtCompany'].mean():.1f}")
        col4.metric("Avg Monthly Income", f"${filtered_df['MonthlyIncome'].mean():,.0f}")
        
        st.divider()

        # Row 2: Attrition Split & Department View
        c1, c2 = st.columns([1, 2])
        
        with c1:
            st.subheader("Attrition Split")
            # Donut Chart for Attrition
            fig_donut = px.pie(filtered_df, names='Attrition', hole=0.4, 
                               color='Attrition', color_discrete_map={'Yes':'#FF4B4B', 'No':'#00CC96'},
                               title="Overall Attrition Distribution")
            st.plotly_chart(fig_donut, use_container_width=True)
            
        with c2:
            st.subheader("Department Breakdown")
            # Stacked Bar Chart (Attrition by Dept)
            dept_counts = filtered_df.groupby(['Department', 'Attrition']).size().reset_index(name='Count')
            fig_dept = px.bar(dept_counts, x='Department', y='Count', color='Attrition', 
                              title="Attrition by Department", barmode='group',
                              color_discrete_map={'Yes':'#FF4B4B', 'No':'#00CC96'})
            st.plotly_chart(fig_dept, use_container_width=True)

        # Row 3: Demographics
        st.subheader("Demographic Insights")
        d1, d2 = st.columns(2)
        with d1:
            fig_age = px.histogram(filtered_df, x="Age", color="Attrition", nbins=30, 
                                   title="Age Distribution by Attrition Status",
                                   color_discrete_map={'Yes':'#FF4B4B', 'No':'#00CC96'}, marginal="box")
            st.plotly_chart(fig_age, use_container_width=True)
        with d2:
            # Calculate percentage attrition by education field
            edu_attrition = filtered_df.groupby("EducationField")["Attrition"].value_counts(normalize=True).reset_index(name="Percentage")
            edu_attrition['Percentage'] = edu_attrition['Percentage'] * 100
            fig_edu = px.bar(edu_attrition, x="Percentage", y="EducationField", color="Attrition", orientation='h',
                             title="Attrition Risk by Education Field (%)",
                             color_discrete_map={'Yes':'#FF4B4B', 'No':'#00CC96'})
            st.plotly_chart(fig_edu, use_container_width=True)

    # --- TAB 2: DEEP DIVE ANALYTICS ---
    with tab2:
        st.subheader("Root Cause Analysis")
        
        # 1. Sunburst Chart for Hierarchical View
        st.markdown("**1. Where is attrition happening? (Click center to drill down: Department -> Job Role -> Attrition)**")
        try:
            fig_sun = px.sunburst(filtered_df, path=['Department', 'JobRole', 'Attrition'], 
                                  color='Attrition', color_discrete_map={'Yes':'#FF4B4B', 'No':'#00CC96', '(?)':'#ddd'},
                                  title="Hierarchical Attrition View")
            st.plotly_chart(fig_sun, use_container_width=True)
        except:
            st.warning("Please select fewer filters to generate the Sunburst chart.")

        # 2. Income & Overtime Analysis
        row2_1, row2_2 = st.columns(2)
        with row2_1:
            st.markdown("**2. Monthly Income Distribution**")
            # Violin Plot for detailed distribution
            fig_vio = px.violin(filtered_df, y="MonthlyIncome", x="Attrition", color="Attrition", box=True,
                                points="all", title="Income Distribution: Leavers vs Stayers",
                                color_discrete_map={'Yes':'#FF4B4B', 'No':'#00CC96'})
            st.plotly_chart(fig_vio, use_container_width=True)
        
        with row2_2:
            st.markdown("**3. Impact of Overtime**")
            ot_counts = filtered_df.groupby(['OverTime', 'Attrition']).size().reset_index(name='Count')
            fig_ot = px.bar(ot_counts, x="OverTime", y="Count", color="Attrition", barmode='group',
                             title="Overtime: A Major Driver?",
                             color_discrete_map={'Yes':'#FF4B4B', 'No':'#00CC96'})
            st.plotly_chart(fig_ot, use_container_width=True)

        # 3. Work Environment & Satisfaction
        st.divider()
        st.markdown("**4. Satisfaction & Environment Analysis**")
        
        c1, c2 = st.columns(2)
        with c1:
            # KDE Plot for Distance
            try:
                # Filter data
                x1 = filtered_df[filtered_df['Attrition'] == 'Yes']['DistanceFromHome']
                x2 = filtered_df[filtered_df['Attrition'] == 'No']['DistanceFromHome']
                
                hist_data = [x1, x2]
                group_labels = ['Left Company', 'Stayed']
                colors = ['#FF4B4B', '#00CC96']

                if len(x1) > 1 and len(x2) > 1:
                    fig_dist = ff.create_distplot(hist_data, group_labels, show_hist=False, colors=colors)
                    fig_dist.update_layout(title_text="Commute Distance Density Plot (KDE)")
                    st.plotly_chart(fig_dist, use_container_width=True)
                else:
                    st.info("Not enough data in current selection for Density Plot.")
            except Exception as e:
                st.error(f"Not enough data to generate KDE plot. ({e})")

        with c2:
            # Heatmap: Job Satisfaction vs Job Role
            st.write("**Job Satisfaction Heatmap by Role**")
            # FIX: Use 'Age' column for counting since 'EmployeeNumber' was dropped
            heatmap_data = filtered_df.pivot_table(index='JobRole', columns='JobSatisfaction', values='Age', aggfunc='count', fill_value=0)
            fig_heat = px.imshow(heatmap_data, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                                 title="Count of Employees by Satisfaction Level (1=Low, 4=High)")
            st.plotly_chart(fig_heat, use_container_width=True)
            
        # 4. Manager Relationship
        st.markdown("**5. Years with Current Manager**")
        fig_mgr = px.box(filtered_df, x="Attrition", y="YearsWithCurrManager", color="Attrition",
                         title="Does Manager Stability Matter?", 
                         color_discrete_map={'Yes':'#FF4B4B', 'No':'#00CC96'})
        st.plotly_chart(fig_mgr, use_container_width=True)

    # --- TAB 3: PRESCRIPTIVE ENGINE ---
    with tab3:
        st.header("🔮 Employee Risk Predictor & Intervention System")
        st.info("This tool uses Logistic Regression to calculate the probability of a specific employee leaving.")
        
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Age", 18, 60, 30)
                distance = st.number_input("Distance From Home (km)", 1, 30, 10)
                overtime = st.selectbox("OverTime", ["Yes", "No"])
            with c2:
                income = st.number_input("Monthly Income", 1000, 20000, 4000)
                job_role = st.selectbox("Job Role", raw_df['JobRole'].unique())
                years_at_company = st.number_input("Years at Company", 0, 40, 2)
            with c3:
                satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 2)
                env_satisfaction = st.slider("Env Satisfaction (1-4)", 1, 4, 2)
                stock_level = st.selectbox("Stock Option Level", [0, 1, 2, 3])

            submit_btn = st.form_submit_button("Predict Attrition Risk")

        if submit_btn:
            # Create input dataframe for prediction
            input_data = X.iloc[0:1].copy()
            for col in input_data.columns: input_data[col] = 0 
            
            # Map user inputs
            input_data['Age'] = age
            input_data['DistanceFromHome'] = distance
            input_data['MonthlyIncome'] = income
            input_data['JobSatisfaction'] = satisfaction
            input_data['EnvironmentSatisfaction'] = env_satisfaction
            input_data['YearsAtCompany'] = years_at_company
            input_data['StockOptionLevel'] = stock_level
            
            # Encode categorical inputs
            try:
                input_data['OverTime'] = label_encoders['OverTime'].transform([overtime])[0]
                input_data['JobRole'] = label_encoders['JobRole'].transform([job_role])[0]
                
                # Get Probability
                prob = model.predict_proba(input_data)[0][1]
                
                col_res1, col_res2 = st.columns([1, 2])
                with col_res1:
                    st.metric("Attrition Risk Score", f"{prob:.1%}")
                    if prob > 0.5: st.error("⚠️ High Risk")
                    elif prob > 0.3: st.warning("⚠️ Medium Risk")
                    else: st.success("✅ Low Risk")
                
                with col_res2:
                    st.subheader("Recommended Interventions")
                    interventions = []
                    if overtime == "Yes": interventions.append("🔴 **Burnout Risk:** Employee is working overtime. Review workload distribution.")
                    if income < 3000: interventions.append("💰 **Compensation Risk:** Income is below average. Consider a market adjustment.")
                    if satisfaction < 3: interventions.append("🗣️ **Engagement Risk:** Low satisfaction. Schedule a 1-on-1 meeting immediately.")
                    if distance > 15: interventions.append("🚗 **Commute Risk:** High commute distance. Offer hybrid work options.")
                    if years_at_company > 5 and stock_level == 0: interventions.append("📉 **Retention Risk:** Long tenure but no stock options. Consider granting stock.")
                    
                    if not interventions and prob < 0.3:
                        st.info("Employee is likely stable. Continue standard engagement.")
                    else:
                        for i in interventions:
                            st.write(i)
            except Exception as e:
                st.error(f"Error during prediction: {e}")

else:
    st.write("Please ensure the dataset is loaded correctly.")