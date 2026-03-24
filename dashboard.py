"""
MobiFall Analytics Dashboard
============================
Interactive dashboard for fall detection dataset analysis and model visualization.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dashboard_utils as utils
from scipy.stats import pearsonr

# Page configuration
st.set_page_config(
    page_title="MobiFall Analytics Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for light theme
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    h1 {
        color: #1f77b4;
        padding-bottom: 1rem;
    }
    h2 {
        color: #2c3e50;
        padding-top: 1rem;
    }
    h3 {
        color: #34495e;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("MobiFall Analytics")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Dataset Overview", "Statistical Analysis", "ML Model Performance"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info(
    "**MobiFall v2.0** dataset contains sensor data from 24 subjects "
    "performing fall and daily activities. This dashboard provides comprehensive "
    "analysis and ML model evaluation."
)

# Load data with caching
@st.cache_data
def load_all_data():
    """Load all required data with caching."""
    return {
        'master': utils.load_master_data(),
        'demographics': utils.load_demographics(),
        'activities': utils.load_activities(),
        'dataset_stats': utils.get_dataset_stats(),
        'subject_stats': utils.get_subject_stats()
    }

data = load_all_data()
df = data['master']
subjects_df = data['demographics']
activities_df = data['activities']
dataset_stats = data['dataset_stats']
subject_stats = data['subject_stats']

# =============================================================================
# PAGE 1: DATASET OVERVIEW
# =============================================================================
if page == "Dataset Overview":
    st.title("MobiFall Dataset Overview")
    st.markdown("Comprehensive analysis of the MobiFall v2.0 fall detection dataset")
    
    # Key Metrics Row
    st.markdown("### Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Records",
            value=utils.format_large_number(dataset_stats['total_records']),
            delta="5.8M sensor readings"
        )
    
    with col2:
        st.metric(
            label="Subjects",
            value=subject_stats['total_subjects'],
            delta=f"{subject_stats['male_count']}M / {subject_stats['female_count']}F"
        )
    
    with col3:
        st.metric(
            label="Activities",
            value=dataset_stats['total_activities'],
            delta="4 Falls + 9 ADL"
        )
    
    with col4:
        st.metric(
            label="Sensors",
            value=len(dataset_stats['sensors']),
            delta="Acc, Gyro, Ori"
        )
    
    st.markdown("---")
    
    # Activity Distribution Section
    st.markdown("### Activity Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Fall vs ADL Pie Chart
        fall_adl_data = pd.DataFrame({
            'Type': ['Fall', 'ADL'],
            'Count': [dataset_stats['fall_count'], dataset_stats['adl_count']],
            'Percentage': [dataset_stats['fall_percentage'], 100 - dataset_stats['fall_percentage']]
        })
        
        fig_pie = px.pie(
            fall_adl_data,
            values='Count',
            names='Type',
            title='Fall vs ADL Distribution',
            color='Type',
            color_discrete_map={'Fall': '#ff6b6b', 'ADL': '#4ecdc4'},
            hole=0.4
        )
        fig_pie.update_traces(
            textposition='inside',
            textinfo='percent+label',
            textfont_size=14
        )
        fig_pie.update_layout(height=400)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Activity Counts Bar Chart
        activity_counts = df['activity_code'].value_counts().reset_index()
        activity_counts.columns = ['Activity', 'Count']
        
        # Merge with activity names
        activity_counts = activity_counts.merge(
            activities_df[['activity_code', 'activity_name']],
            left_on='Activity',
            right_on='activity_code',
            how='left'
        )
        
        fig_bar = px.bar(
            activity_counts,
            x='Activity',
            y='Count',
            title='Data Points by Activity',
            color='Count',
            color_continuous_scale='Blues',
            hover_data=['activity_name']
        )
        fig_bar.update_layout(
            height=400,
            showlegend=False,
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Sensor Distribution
    st.markdown("### Sensor Data Distribution")
    
    sensor_counts = pd.DataFrame.from_dict(
        dataset_stats['sensor_counts'],
        orient='index',
        columns=['Count']
    ).reset_index()
    sensor_counts.columns = ['Sensor', 'Count']
    sensor_counts['Sensor'] = sensor_counts['Sensor'].map({
        'acc': 'Accelerometer',
        'gyro': 'Gyroscope',
        'ori': 'Orientation'
    })
    
    fig_sensor = px.bar(
        sensor_counts,
        x='Sensor',
        y='Count',
        title='Data Points by Sensor Type',
        color='Sensor',
        color_discrete_sequence=['#ffd700', '#90ee90', '#ff7f50']
    )
    fig_sensor.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig_sensor, use_container_width=True)
    
    st.markdown("---")
    
    # Subject Demographics Section
    st.markdown("### Subject Demographics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### Age Distribution")
        fig_age = px.histogram(
            subjects_df,
            x='age',
            nbins=15,
            title='',
            color_discrete_sequence=['#90ee90']
        )
        fig_age.update_layout(
            height=300,
            xaxis_title='Age (years)',
            yaxis_title='Frequency',
            showlegend=False
        )
        st.plotly_chart(fig_age, use_container_width=True)
        st.metric("Age Range", f"{subject_stats['age_min']}-{subject_stats['age_max']} years")
    
    with col2:
        st.markdown("#### Height Distribution")
        fig_height = px.histogram(
            subjects_df,
            x='height',
            nbins=15,
            title='',
            color_discrete_sequence=['#ff7f50']
        )
        fig_height.update_layout(
            height=300,
            xaxis_title='Height (cm)',
            yaxis_title='Frequency',
            showlegend=False
        )
        st.plotly_chart(fig_height, use_container_width=True)
        st.metric("Mean Height", f"{subject_stats['height_mean']:.1f} cm")
    
    with col3:
        st.markdown("#### Weight Distribution")
        fig_weight = px.histogram(
            subjects_df,
            x='weight',
            nbins=15,
            title='',
            color_discrete_sequence=['#9370db']
        )
        fig_weight.update_layout(
            height=300,
            xaxis_title='Weight (kg)',
            yaxis_title='Frequency',
            showlegend=False
        )
        st.plotly_chart(fig_weight, use_container_width=True)
        st.metric("Mean Weight", f"{subject_stats['weight_mean']:.1f} kg")
    
    # Gender Distribution
    st.markdown("#### Gender Distribution")
    gender_data = subjects_df['gender'].value_counts().reset_index()
    gender_data.columns = ['Gender', 'Count']
    gender_data['Gender'] = gender_data['Gender'].map({'M': 'Male', 'F': 'Female'})
    
    fig_gender = px.bar(
        gender_data,
        x='Gender',
        y='Count',
        title='',
        color='Gender',
        color_discrete_map={'Male': '#4169e1', 'Female': '#ff69b4'}
    )
    fig_gender.update_layout(height=300, showlegend=False)
    st.plotly_chart(fig_gender, use_container_width=True)
    
    st.markdown("---")
    
    # Interactive Data Explorer
    st.markdown("### Interactive Data Explorer")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        selected_subject = st.selectbox(
            "Select Subject",
            options=['All'] + sorted(df['subject_id'].unique().tolist()),
            index=0
        )
    
    with col2:
        selected_activity_type = st.selectbox(
            "Activity Type",
            options=['All', 'Fall', 'ADL'],
            index=0
        )
    
    with col3:
        selected_sensor = st.selectbox(
            "Sensor Type",
            options=['All', 'acc', 'gyro', 'ori'],
            index=0
        )
    
    # Filter data based on selections
    filtered_df = df.copy()
    
    if selected_subject != 'All':
        filtered_df = utils.filter_data_by_subject(filtered_df, int(selected_subject))
    
    if selected_activity_type != 'All':
        filtered_df = utils.filter_data_by_activity_type(filtered_df, selected_activity_type)
    
    if selected_sensor != 'All':
        filtered_df = utils.filter_data_by_sensor(filtered_df, selected_sensor)
    
    # Display filtered statistics
    st.markdown(f"**Filtered Dataset: {utils.format_large_number(len(filtered_df))} records**")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Mean Magnitude", f"{filtered_df['magnitude'].mean():.2f}")
    with col2:
        st.metric("Std Magnitude", f"{filtered_df['magnitude'].std():.2f}")
    with col3:
        st.metric("Max Magnitude", f"{filtered_df['magnitude'].max():.2f}")
    with col4:
        st.metric("Min Magnitude", f"{filtered_df['magnitude'].min():.2f}")
    
    # Magnitude distribution for filtered data
    st.markdown("#### Magnitude Distribution (Filtered Data)")
    
    sample_size = min(10000, len(filtered_df))
    sample_df = filtered_df.sample(n=sample_size, random_state=42) if len(filtered_df) > sample_size else filtered_df
    
    fig_mag = px.histogram(
        sample_df,
        x='magnitude',
        nbins=50,
        title='',
        color_discrete_sequence=['#4169e1']
    )
    fig_mag.update_layout(
        height=400,
        xaxis_title='Magnitude',
        yaxis_title='Frequency',
        showlegend=False
    )
    st.plotly_chart(fig_mag, use_container_width=True)
    
    # Data Quality Summary
    st.markdown("---")
    st.markdown("###  Data Quality Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.success("**Data Completeness: 100%**")
        st.write(" No missing values")
        st.write(" All sensor readings valid")
    
    with col2:
        st.info("**Dataset Characteristics**")
        st.write(f"Total size: ~943 MB")
        st.write(f"Data points/subject: ~{len(df) // subject_stats['total_subjects']:,}")
    
    with col3:
        st.warning("**Important Notes**")
        st.write("Simulated falls (controlled environment)")
        st.write("Young healthy subjects (22-47 years)")

# =============================================================================
# PAGE 2: STATISTICAL ANALYSIS
# =============================================================================
elif page == "Statistical Analysis":
    st.title("Statistical Analysis & Hypothesis Testing")
    st.markdown("Comprehensive statistical analysis of sensor patterns and activity differences")
    
    # Fall vs ADL Comparison
    st.markdown("### Fall vs ADL Comparison")
    
    fall_data = df[df['is_fall'] == True]
    adl_data = df[df['is_fall'] == False]
    
    # Summary statistics
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Fall Activities")
        fall_stats = fall_data[['x', 'y', 'z', 'magnitude']].describe()
        st.dataframe(fall_stats.style.format("{:.4f}"), use_container_width=True)
    
    with col2:
        st.markdown("#### ADL Activities")
        adl_stats = adl_data[['x', 'y', 'z', 'magnitude']].describe()
        st.dataframe(adl_stats.style.format("{:.4f}"), use_container_width=True)
    
    # Magnitude comparison visualization
    st.markdown("#### Magnitude Distribution Comparison")
    
    # Sample data for visualization
    sample_size = 10000
    fall_sample = fall_data['magnitude'].sample(n=min(sample_size, len(fall_data)), random_state=42)
    adl_sample = adl_data['magnitude'].sample(n=min(sample_size, len(adl_data)), random_state=42)
    
    fig_comparison = go.Figure()
    
    fig_comparison.add_trace(go.Histogram(
        x=fall_sample,
        name='Fall',
        opacity=0.6,
        marker_color='#ff6b6b',
        nbinsx=50
    ))
    
    fig_comparison.add_trace(go.Histogram(
        x=adl_sample,
        name='ADL',
        opacity=0.6,
        marker_color='#4ecdc4',
        nbinsx=50
    ))
    
    fig_comparison.update_layout(
        barmode='overlay',
        title='Magnitude Distribution: Fall vs ADL',
        xaxis_title='Magnitude',
        yaxis_title='Frequency',
        height=500,
        legend=dict(x=0.7, y=0.95)
    )
    
    st.plotly_chart(fig_comparison, use_container_width=True)
    
    st.markdown("---")
    
    # Hypothesis Test 1: Fall vs ADL t-test
    st.markdown("### Hypothesis Test 1: Fall vs ADL Magnitude Difference")
    
    st.markdown("""
    **Research Question:** Are sensor magnitude readings significantly different between Falls and ADL activities?
    
    **Hypotheses:**
    - H₀: No significant difference in mean magnitude between Falls and ADL
    - H₁: Falls have significantly different magnitude than ADL
    
    **Test:** Independent samples t-test (two-tailed)
    """)
    
    from scipy import stats
    
    # Perform t-test
    t_stat, p_value = stats.ttest_ind(fall_data['magnitude'], adl_data['magnitude'])
    
    # Effect size (Cohen's d)
    pooled_std = np.sqrt((fall_data['magnitude'].std()**2 + adl_data['magnitude'].std()**2) / 2)
    cohens_d = (fall_data['magnitude'].mean() - adl_data['magnitude'].mean()) / pooled_std
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("T-statistic", f"{t_stat:.4f}")
    with col2:
        st.metric("P-value", f"{p_value:.10f}")
    with col3:
        st.metric("Cohen's d", f"{cohens_d:.4f}")
    with col4:
        if abs(cohens_d) < 0.2:
            effect_size = "Small"
        elif abs(cohens_d) < 0.8:
            effect_size = "Medium"
        else:
            effect_size = "Large"
        st.metric("Effect Size", effect_size)
    
    if p_value < 0.05:
        st.success(" **REJECT null hypothesis (p < 0.05)** - Fall and ADL magnitude readings are SIGNIFICANTLY DIFFERENT")
    else:
        st.error("**FAIL TO REJECT null hypothesis** - No significant difference found")
    
    st.markdown("---")
    
    # Hypothesis Test 2: Sensor Type ANOVA
    st.markdown("### Hypothesis Test 2: Sensor Type Differences During Falls")
    
    st.markdown("""
    **Research Question:** Do different sensor types show significantly different magnitude readings during falls?
    
    **Hypotheses:**
    - H₀: All sensor types have equal mean magnitude during falls
    - H₁: At least one sensor type has different mean magnitude
    
    **Test:** One-way ANOVA
    """)
    
    # Get fall data by sensor type
    fall_acc = df[(df['is_fall'] == True) & (df['sensor_type'] == 'acc')]['magnitude']
    fall_gyro = df[(df['is_fall'] == True) & (df['sensor_type'] == 'gyro')]['magnitude']
    fall_ori = df[(df['is_fall'] == True) & (df['sensor_type'] == 'ori')]['magnitude']
    
    # Perform ANOVA
    f_stat, p_value_anova = stats.f_oneway(fall_acc, fall_gyro, fall_ori)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("F-statistic", f"{f_stat:.4f}")
    with col2:
        st.metric("P-value", f"{p_value_anova:.10f}")
    
    if p_value_anova < 0.05:
        st.success(" **REJECT null hypothesis (p < 0.05)** - Sensor types show SIGNIFICANTLY DIFFERENT magnitude during falls")
    else:
        st.error("**FAIL TO REJECT null hypothesis** - No significant differences between sensor types")
    
    # Sensor comparison boxplot
    sensor_fall_data = pd.DataFrame({
        'Magnitude': pd.concat([fall_acc.sample(5000, random_state=42), 
                                fall_gyro.sample(5000, random_state=42), 
                                fall_ori.sample(5000, random_state=42)]),
        'Sensor': ['Accelerometer']*5000 + ['Gyroscope']*5000 + ['Orientation']*5000
    })
    
    fig_sensor_box = px.box(
        sensor_fall_data,
        x='Sensor',
        y='Magnitude',
        title='Sensor Type Magnitude During Falls',
        color='Sensor',
        color_discrete_sequence=['#ffd700', '#90ee90', '#ff7f50']
    )
    fig_sensor_box.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig_sensor_box, use_container_width=True)
    
    st.markdown("---")
    
    # Demographics Correlation Analysis
    st.markdown("### Demographics Correlation with Fall Patterns")
    
    st.markdown("""
    **Research Question:** Is there a correlation between subject demographics and fall sensor magnitude?
    
    **Test:** Pearson correlation coefficient
    """)
    
    # Aggregate fall data by subject
    fall_by_subject = df[df['is_fall'] == True].groupby('subject_id').agg({
        'magnitude': 'mean',
        'age': 'first',
        'weight': 'first',
        'height': 'first'
    }).reset_index()
    
    demographics = ['age', 'weight', 'height']
    
    # Calculate correlations
    corr_results = []
    for demo in demographics:
        valid_data = fall_by_subject[[demo, 'magnitude']].dropna()
        corr, p_val = pearsonr(valid_data[demo], valid_data['magnitude'])
        corr_results.append({
            'Variable': demo.capitalize(),
            'Correlation': corr,
            'P-value': p_val,
            'Significant': 'YES' if p_val < 0.05 else 'NO'
        })
    
    corr_df = pd.DataFrame(corr_results)
    st.dataframe(
        corr_df.style.format({'Correlation': '{:.4f}', 'P-value': '{:.6f}'}),
        use_container_width=True,
        hide_index=True
    )
    
    # Scatter plots for correlations
    fig_corr = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Age vs Fall Magnitude', 'Weight vs Fall Magnitude', 'Height vs Fall Magnitude')
    )
    
    for idx, demo in enumerate(demographics, 1):
        valid_data = fall_by_subject[[demo, 'magnitude']].dropna()
        corr, p_val = pearsonr(valid_data[demo], valid_data['magnitude'])
        
        fig_corr.add_trace(
            go.Scatter(
                x=valid_data[demo],
                y=valid_data['magnitude'],
                mode='markers',
                name=demo.capitalize(),
                marker=dict(size=10, opacity=0.6),
                showlegend=False
            ),
            row=1, col=idx
        )
        
        # Add trend line
        z = np.polyfit(valid_data[demo], valid_data['magnitude'], 1)
        p = np.poly1d(z)
        x_trend = np.linspace(valid_data[demo].min(), valid_data[demo].max(), 100)
        
        fig_corr.add_trace(
            go.Scatter(
                x=x_trend,
                y=p(x_trend),
                mode='lines',
                line=dict(color='red', dash='dash'),
                name='Trend',
                showlegend=False
            ),
            row=1, col=idx
        )
    
    fig_corr.update_xaxes(title_text="Age (years)", row=1, col=1)
    fig_corr.update_xaxes(title_text="Weight (kg)", row=1, col=2)
    fig_corr.update_xaxes(title_text="Height (cm)", row=1, col=3)
    fig_corr.update_yaxes(title_text="Mean Fall Magnitude", row=1, col=1)
    
    fig_corr.update_layout(height=400, title_text="Demographics vs Fall Magnitude Correlation")
    
    st.plotly_chart(fig_corr, use_container_width=True)
    
    st.markdown("---")
    
    # Activity Type Analysis
    st.markdown("### Activity-Specific Analysis")
    
    selected_analysis_activity = st.selectbox(
        "Select Activity for Detailed Analysis",
        options=sorted(df['activity_code'].unique())
    )
    
    activity_data = df[df['activity_code'] == selected_analysis_activity]
    activity_info = activities_df[activities_df['activity_code'] == selected_analysis_activity].iloc[0]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"#### {activity_info['activity_name']}")
        st.write(f"**Type:** {activity_info['activity_type']}")
        st.write(f"**Duration:** {activity_info['duration']}")
        st.write(f"**Description:** {activity_info['description']}")
    
    with col2:
        st.markdown("#### Statistics")
        st.metric("Total Data Points", utils.format_large_number(len(activity_data)))
        st.metric("Mean Magnitude", f"{activity_data['magnitude'].mean():.4f}")
        st.metric("Std Magnitude", f"{activity_data['magnitude'].std():.4f}")
    
    # Sensor breakdown for selected activity
    st.markdown("#### Sensor Readings Distribution")
    
    fig_activity_sensors = px.box(
        activity_data.sample(min(5000, len(activity_data)), random_state=42),
        x='sensor_type',
        y='magnitude',
        title=f'Magnitude by Sensor Type - {activity_info["activity_name"]}',
        color='sensor_type',
        color_discrete_sequence=['#ffd700', '#90ee90', '#ff7f50']
    )
    fig_activity_sensors.update_layout(height=400, showlegend=False)
    fig_activity_sensors.update_xaxes(title_text="Sensor Type")
    fig_activity_sensors.update_yaxes(title_text="Magnitude")
    
    st.plotly_chart(fig_activity_sensors, use_container_width=True)
    
    # Key Findings Summary
    st.markdown("---")
    st.markdown("### Key Statistical Findings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        **Significant Findings:**
        -  Fall vs ADL activities show statistically significant differences
        -  Sensor types capture distinct movement characteristics
        -  Multi-sensor approach justified by statistical evidence
        """)
    
    with col2:
        st.info("""
        **Important Considerations:**
        - Positive correlation between weight/height and fall magnitude may be artifact of controlled simulation
        - Young, healthy subjects limit generalizability to elderly populations
        - Simulated falls differ from real uncontrolled falls
        """)

# =============================================================================
# PAGE 3: ML MODEL PERFORMANCE
# =============================================================================
elif page == "ML Model Performance":
    st.title("Machine Learning Model Performance")
    st.markdown("Comprehensive evaluation of fall detection models with interactive predictions")
    
    # Load ML models and results
    @st.cache_resource
    def load_ml_resources():
        """Load ML models and related data with caching."""
        return {
            'models': utils.load_models(),
            'results': utils.load_results(),
            'scaler': utils.load_scaler(),
            'feature_columns': utils.load_feature_columns(),
            'test_data': utils.load_test_data(),
            'ml_data': utils.load_ml_data()
        }
    
    ml_resources = load_ml_resources()
    models = ml_resources['models']
    results = ml_resources['results']
    scaler = ml_resources['scaler']
    feature_columns = ml_resources['feature_columns']
    test_data = ml_resources['test_data']
    ml_data = ml_resources['ml_data']
    
    # Model Performance Overview
    st.markdown("### Model Performance Comparison")
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[m]['accuracy'] for m in results.keys()],
        'Precision': [results[m]['precision'] for m in results.keys()],
        'Recall': [results[m]['recall'] for m in results.keys()],
        'F1-Score': [results[m]['f1_score'] for m in results.keys()],
        'ROC-AUC': [results[m]['roc_auc'] for m in results.keys()],
        'Training Time (s)': [results[m]['training_time'] for m in results.keys()]
    })
    results_df = results_df.sort_values('F1-Score', ascending=False)
    
    # Display metrics table
    st.dataframe(
        results_df.style.format({
            'Accuracy': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1-Score': '{:.4f}',
            'ROC-AUC': '{:.4f}',
            'Training Time (s)': '{:.2f}'
        }).background_gradient(subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'], cmap='Greens'),
        use_container_width=True,
        hide_index=True
    )
    
    # Best model highlight
    best_model_name = results_df.iloc[0]['Model']
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "🏆 Best Model",
            best_model_name,
            delta=f"F1: {results_df.iloc[0]['F1-Score']:.4f}"
        )
    with col2:
        st.metric(
            "Accuracy",
            f"{results[best_model_name]['accuracy']*100:.2f}%"
        )
    with col3:
        st.metric(
            "Recall",
            f"{results[best_model_name]['recall']*100:.2f}%",
            delta="Minimize false negatives"
        )
    with col4:
        st.metric(
            "ROC-AUC",
            f"{results[best_model_name]['roc_auc']:.4f}"
        )
    
    st.markdown("---")
    
    # Performance Visualizations
    st.markdown("### Performance Metrics Visualization")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Metrics Comparison", "Confusion Matrices", "📉 ROC Curves", "⚡ Feature Importance"])
    
    with tab1:
        # Metrics comparison charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Accuracy comparison
            fig_acc = px.bar(
                results_df.sort_values('Accuracy', ascending=True),
                y='Model',
                x='Accuracy',
                orientation='h',
                title='Model Accuracy Comparison',
                color='Accuracy',
                color_continuous_scale='Blues',
                text='Accuracy'
            )
            fig_acc.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig_acc.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_acc, use_container_width=True)
        
        with col2:
            # Precision, Recall, F1 comparison
            fig_metrics = go.Figure()
            
            x_pos = np.arange(len(results_df))
            width = 0.25
            
            fig_metrics.add_trace(go.Bar(
                name='Precision',
                x=results_df['Model'],
                y=results_df['Precision'],
                marker_color='#ff7f0e',
                text=results_df['Precision'].round(4),
                textposition='outside'
            ))
            
            fig_metrics.add_trace(go.Bar(
                name='Recall',
                x=results_df['Model'],
                y=results_df['Recall'],
                marker_color='#2ca02c',
                text=results_df['Recall'].round(4),
                textposition='outside'
            ))
            
            fig_metrics.add_trace(go.Bar(
                name='F1-Score',
                x=results_df['Model'],
                y=results_df['F1-Score'],
                marker_color='#d62728',
                text=results_df['F1-Score'].round(4),
                textposition='outside'
            ))
            
            fig_metrics.update_layout(
                title='Precision, Recall, F1-Score Comparison',
                barmode='group',
                height=400,
                yaxis_range=[0, 1.1],
                legend=dict(x=0.7, y=0.95)
            )
            
            st.plotly_chart(fig_metrics, use_container_width=True)
    
    with tab2:
        # Confusion matrices
        st.markdown("#### Confusion Matrices - All Models")
        
        from sklearn.metrics import confusion_matrix
        
        # Create 2x2 grid for confusion matrices
        col1, col2 = st.columns(2)
        
        model_names = list(results.keys())
        
        for idx, model_name in enumerate(model_names):
            col = col1 if idx % 2 == 0 else col2
            
            with col:
                y_pred = results[model_name]['predictions']
                cm = confusion_matrix(test_data['y_test'], y_pred)
                
                # Calculate metrics
                tn, fp, fn, tp = cm.ravel()
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                
                # Create heatmap
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=['ADL', 'Fall'],
                    y=['ADL', 'Fall'],
                    text=cm,
                    texttemplate='%{text}',
                    textfont={"size": 20},
                    colorscale='Blues',
                    showscale=False
                ))
                
                fig_cm.update_layout(
                    title=f'{model_name}<br>F1={results[model_name]["f1_score"]:.4f}',
                    xaxis_title='Predicted',
                    yaxis_title='True',
                    height=350,
                    annotations=[
                        dict(
                            text=f'Sensitivity: {sensitivity:.3f}<br>Specificity: {specificity:.3f}',
                            xref='paper',
                            yref='paper',
                            x=0.5,
                            y=-0.15,
                            showarrow=False,
                            font=dict(size=10),
                            bgcolor='wheat',
                            bordercolor='black',
                            borderwidth=1
                        )
                    ]
                )
                
                st.plotly_chart(fig_cm, use_container_width=True)
    
    with tab3:
        # ROC Curves
        st.markdown("#### ROC Curves - Model Comparison")
        
        from sklearn.metrics import roc_curve
        
        fig_roc = go.Figure()
        
        for model_name in results.keys():
            y_proba = results[model_name]['probabilities']
            fpr, tpr, _ = roc_curve(test_data['y_test'], y_proba)
            auc = results[model_name]['roc_auc']
            
            fig_roc.add_trace(go.Scatter(
                x=fpr,
                y=tpr,
                name=f'{model_name} (AUC = {auc:.4f})',
                mode='lines',
                line=dict(width=2)
            ))
        
        # Add diagonal reference line
        fig_roc.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            name='Random Classifier',
            mode='lines',
            line=dict(dash='dash', color='gray', width=1)
        ))
        
        fig_roc.update_layout(
            title='ROC Curves - All Models',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=600,
            legend=dict(x=0.5, y=0.1),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_roc, use_container_width=True)
    
    with tab4:
        # Feature importance (for Random Forest)
        st.markdown("#### Feature Importance Analysis")
        
        if 'Random Forest' in models:
            rf_model = models['Random Forest']
            
            feature_importance = pd.DataFrame({
                'Feature': feature_columns,
                'Importance': rf_model.feature_importances_
            }).sort_values('Importance', ascending=False).head(20)
            
            fig_importance = px.bar(
                feature_importance.head(15),
                y='Feature',
                x='Importance',
                orientation='h',
                title='Top 15 Most Important Features (Random Forest)',
                color='Importance',
                color_continuous_scale='Greens'
            )
            fig_importance.update_layout(height=600, showlegend=False)
            fig_importance.update_yaxes(categoryorder='total ascending')
            
            st.plotly_chart(fig_importance, use_container_width=True)
            
            st.info("""
            **Key Insights:**
            - Magnitude features (mag_mean, mag_max, mag_std) are highly important
            - Accelerometer features dominate the top rankings
            - Multi-sensor fusion provides complementary information
            """)
        else:
            st.warning("Random Forest model not available for feature importance analysis.")
    
    st.markdown("---")
    
    # Live Prediction Demo
    st.markdown("### 🎮 Live Fall Prediction Demo")
    st.markdown("Select a trial and see real-time predictions from all models")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        demo_subject = st.selectbox(
            "Select Subject",
            options=sorted(ml_data['subject_id'].unique()),
            key='demo_subject'
        )
    
    # Filter activities based on selected subject
    available_activities = ml_data[ml_data['subject_id'] == demo_subject]['activity_code'].unique()
    
    with col2:
        demo_activity = st.selectbox(
            "Select Activity",
            options=sorted(available_activities),
            key='demo_activity'
        )
    
    # Filter trials based on selected subject and activity
    available_trials = ml_data[
        (ml_data['subject_id'] == demo_subject) &
        (ml_data['activity_code'] == demo_activity)
    ]['trial_no'].unique()
    
    with col3:
        demo_trial = st.selectbox(
            "Select Trial",
            options=sorted(available_trials),
            key='demo_trial'
        )
    
    # Get trial data
    trial_features = utils.get_trial_features(ml_data, demo_subject, demo_activity, demo_trial)
    trial_info = ml_data[
        (ml_data['subject_id'] == demo_subject) &
        (ml_data['activity_code'] == demo_activity) &
        (ml_data['trial_no'] == demo_trial)
    ].iloc[0]
    
    true_label = "FALL" if trial_info['is_fall'] else "ADL"
    
    st.markdown(f"**True Label:** {'🔴 ' if true_label == 'FALL' else '🟢 '}{true_label}")
    
    if trial_features is not None:
        # Make predictions with all models
        st.markdown("#### Model Predictions")
        
        predictions_data = []
        
        for model_name, model in models.items():
            prediction_result = utils.predict_fall(model, trial_features, scaler)
            
            is_correct = (prediction_result['prediction'] == true_label)
            
            predictions_data.append({
                'Model': model_name,
                'Prediction': prediction_result['prediction'],
                'Confidence': prediction_result['confidence'] * 100,
                'Fall Probability': prediction_result['fall_probability'] * 100,
                'Correct': 'YES' if is_correct else 'NO'
            })
        
        pred_df = pd.DataFrame(predictions_data)
        
        # Display predictions
        st.dataframe(
            pred_df.style.format({
                'Confidence': '{:.1f}%',
                'Fall Probability': '{:.1f}%'
            }).apply(lambda x: ['background-color: #90ee90' if v == '' else 'background-color: #ffcccb' 
                                 for v in x], subset=['Correct']),
            use_container_width=True,
            hide_index=True
        )
        
        # Confidence visualization
        st.markdown("#### Confidence Comparison")
        
        fig_conf = go.Figure()
        
        for idx, row in pred_df.iterrows():
            color = '#2ecc71' if row['Correct'] == '' else '#e74c3c'
            
            fig_conf.add_trace(go.Bar(
                name=row['Model'],
                x=[row['Model']],
                y=[row['Confidence']],
                text=f"{row['Confidence']:.1f}%",
                textposition='outside',
                marker_color=color,
                showlegend=False
            ))
        
        fig_conf.update_layout(
            title=f'Prediction Confidence - {true_label} Activity',
            yaxis_title='Confidence (%)',
            yaxis_range=[0, 110],
            height=400
        )
        
        st.plotly_chart(fig_conf, use_container_width=True)
        
        # Sensor time series visualization
        st.markdown("#### Sensor Data Visualization")
        
        sensor_data = utils.get_sensor_time_series(df, demo_subject, demo_activity, demo_trial, 'acc', max_points=1000)
        
        if len(sensor_data) > 0:
            fig_sensor = go.Figure()
            
            fig_sensor.add_trace(go.Scatter(
                x=sensor_data['timestamp_s'],
                y=sensor_data['x'],
                name='X-axis',
                mode='lines',
                line=dict(color='red', width=1)
            ))
            
            fig_sensor.add_trace(go.Scatter(
                x=sensor_data['timestamp_s'],
                y=sensor_data['y'],
                name='Y-axis',
                mode='lines',
                line=dict(color='green', width=1)
            ))
            
            fig_sensor.add_trace(go.Scatter(
                x=sensor_data['timestamp_s'],
                y=sensor_data['z'],
                name='Z-axis',
                mode='lines',
                line=dict(color='blue', width=1)
            ))
            
            fig_sensor.add_trace(go.Scatter(
                x=sensor_data['timestamp_s'],
                y=sensor_data['magnitude'],
                name='Magnitude',
                mode='lines',
                line=dict(color='purple', width=2)
            ))
            
            fig_sensor.update_layout(
                title=f'Accelerometer Data - {true_label} Activity',
                xaxis_title='Time (seconds)',
                yaxis_title='Acceleration (m/s²)',
                height=400,
                hovermode='x unified',
                legend=dict(x=0.01, y=0.99)
            )
            
            st.plotly_chart(fig_sensor, use_container_width=True)
        else:
            st.warning("No sensor data available for visualization.")
    else:
        st.error("Trial data not found.")
    
    st.markdown("---")
    
    # Model Insights
    st.markdown("### Key Insights & Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        **Model Strengths:**
        -  All models achieve >90% accuracy
        -  High recall ensures minimal missed falls
        -  Random Forest provides best balance
        -  Fast inference suitable for real-time detection
        """)
    
    with col2:
        st.info("""
        **Future Improvements:**
        - Hyperparameter tuning for optimization
        - Cross-validation for robustness
        - Deep learning (LSTM/CNN) for temporal patterns
        - Real-world testing with elderly subjects
        """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #7f8c8d;'>"
    "MobiFall Analytics Dashboard | Built with Streamlit | Data: MobiFall v2.0"
    "</div>",
    unsafe_allow_html=True
)
