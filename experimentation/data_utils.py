import pandas as pd
import numpy as np
import os

def load_and_preprocess_oulad(dataset_dir):
    print("Loading datasets...")
    studentInfo = pd.read_csv(os.path.join(dataset_dir, 'studentInfo.csv'))
    studentRegistration = pd.read_csv(os.path.join(dataset_dir, 'studentRegistration.csv'))
    studentVle = pd.read_csv(os.path.join(dataset_dir, 'studentVle.csv'))
    vle = pd.read_csv(os.path.join(dataset_dir, 'vle.csv'))
    studentAssessment = pd.read_csv(os.path.join(dataset_dir, 'studentAssessment.csv'))
    assessments = pd.read_csv(os.path.join(dataset_dir, 'assessments.csv'))

    # Merge info and registration
    info = pd.merge(studentInfo, studentRegistration, on=['code_module', 'code_presentation', 'id_student'], how='left')
    
    # 1. Remove students with final_result = Withdrawn where withdrawal occurred in first 7 days
    info = info[~((info['final_result'] == 'Withdrawn') & (info['date_unregistration'] <= 7))]
    
    # Label: at_risk = 1 if final_result in {Fail, Withdrawn}, else 0
    info['at_risk'] = info['final_result'].isin(['Fail', 'Withdrawn']).astype(int)
    
    # Ensure students have an index for merging
    valid_students = info[['code_module', 'code_presentation', 'id_student', 'at_risk', 'studied_credits', 'num_of_prev_attempts', 'disability']]

    print("Processing VLE data...")
    # Map vle to activity_type
    studentVle = pd.merge(studentVle, vle[['id_site', 'activity_type']], on='id_site', how='left')
    
    # Convert 'date' to 'week' (0-indexed roughly, divide by 7)
    studentVle['week'] = (studentVle['date'] // 7).clip(lower=0)
    
    # Drop students with < 3 weeks of VLE interaction data
    student_weeks_count = studentVle.groupby(['code_module', 'code_presentation', 'id_student'])['week'].nunique().reset_index(name='num_weeks')
    valid_student_keys = student_weeks_count[student_weeks_count['num_weeks'] >= 3]
    studentVle = pd.merge(studentVle, valid_student_keys[['code_module', 'code_presentation', 'id_student']], on=['code_module', 'code_presentation', 'id_student'], how='inner')
    
    # Also restrict info to these students
    valid_students = pd.merge(valid_students, valid_student_keys[['code_module', 'code_presentation', 'id_student']], on=['code_module', 'code_presentation', 'id_student'], how='inner')

    # Weekly VLE aggregations
    # total_clicks_week, days_active_week, resource_diversity, forum_participation
    vle_weekly = studentVle.groupby(['code_module', 'code_presentation', 'id_student', 'week']).agg(
        total_clicks_week=('sum_click', 'sum'),
        days_active_week=('date', 'nunique'),
        resource_diversity=('activity_type', 'nunique'),
        forum_participation=('activity_type', lambda x: (x == 'forumng').sum())
    ).reset_index()

    # Cap weekly VLE click counts at 99th percentile
    p99 = vle_weekly['total_clicks_week'].quantile(0.99)
    vle_weekly['total_clicks_week'] = vle_weekly['total_clicks_week'].clip(upper=p99)

    print("Processing Assessment data...")
    # Assessments
    assessments_info = pd.merge(studentAssessment, assessments, on='id_assessment', how='left')
    assessments_info['score'] = assessments_info['score'].fillna(0)
    assessments_info['week'] = (assessments_info['date_submitted'] // 7).clip(lower=0)
    assessments_info['submission_lag_days'] = assessments_info['date_submitted'] - assessments_info['date']
    
    ass_weekly = assessments_info.groupby(['code_module', 'code_presentation', 'id_student', 'week']).agg(
        score_sum=('score', 'sum'),
        assessments_submitted=('id_assessment', 'count'),
        submission_lag_days=('submission_lag_days', 'mean')
    ).reset_index()

    print("Merging features into student-week format...")
    # Create a base grid of student-weeks (from week 0 to max_week for each student)
    max_weeks = vle_weekly.groupby(['code_module', 'code_presentation', 'id_student'])['week'].max().reset_index()
    base_grid = []
    for _, row in max_weeks.iterrows():
        weeks = list(range(0, int(row['week']) + 1))
        for w in weeks:
            base_grid.append([row['code_module'], row['code_presentation'], row['id_student'], w])
    
    df = pd.DataFrame(base_grid, columns=['code_module', 'code_presentation', 'id_student', 'week'])
    
    # Merge VLE
    df = pd.merge(df, vle_weekly, on=['code_module', 'code_presentation', 'id_student', 'week'], how='left')
    df.fillna({'total_clicks_week': 0, 'days_active_week': 0, 'resource_diversity': 0, 'forum_participation': 0}, inplace=True)
    
    # Add rolling VLE features
    df = df.sort_values(['code_module', 'code_presentation', 'id_student', 'week'])
    df['avg_clicks_7d'] = df['total_clicks_week'] # It's already weekly, we'll approximate avg daily clicks in that week
    df['avg_clicks_7d'] = df['total_clicks_week'] / 7.0 
    
    df['click_trend'] = df.groupby(['code_module', 'code_presentation', 'id_student'])['total_clicks_week'].diff().fillna(0)
    
    # Merge Assessments
    df = pd.merge(df, ass_weekly, on=['code_module', 'code_presentation', 'id_student', 'week'], how='left')
    df.fillna({'score_sum': 0, 'assessments_submitted': 0, 'submission_lag_days': 0}, inplace=True)
    
    df['cumulative_score'] = df.groupby(['code_module', 'code_presentation', 'id_student'])['score_sum'].cumsum()
    df['cumulative_assessments'] = df.groupby(['code_module', 'code_presentation', 'id_student'])['assessments_submitted'].cumsum()
    df['submission_rate'] = df['cumulative_assessments'] / (df['week'] + 1) # Approximation of rate over weeks
    df['score_trend'] = df.groupby(['code_module', 'code_presentation', 'id_student'])['score_sum'].diff().fillna(0)
    
    # Merge Demographic and Target
    df = pd.merge(df, valid_students, on=['code_module', 'code_presentation', 'id_student'], how='left')
    
    # Convert disability to numeric
    df['disability'] = (df['disability'] == 'Y').astype(int)
    
    # Partition into clients
    # Client A: CCC, DDD, 2013B
    # Client B: EEE, FFF, 2013B
    # Client C: CCC, DDD, 2014B
    # Client D: EEE, FFF, 2014B
    
    def get_client(row):
        mod, pres = row['code_module'], row['code_presentation']
        if pres == '2013B':
            if mod in ['CCC', 'DDD']: return 'A'
            if mod in ['EEE', 'FFF']: return 'B'
        elif pres == '2014B':
            if mod in ['CCC', 'DDD']: return 'C'
            if mod in ['EEE', 'FFF']: return 'D'
        return 'Unknown'
        
    df['client'] = df.apply(get_client, axis=1)
    
    # Filter out unknown
    df = df[df['client'].isin(['A', 'B', 'C', 'D'])].copy()
    
    # Fill any remaining NaNs with 0 to prevent downstream errors in LogisticRegression
    df.fillna(0, inplace=True)
    
    print("Scaling continuous features per institution...")
    # Min-max scaling per institution
    continuous_features = [
        'total_clicks_week', 'avg_clicks_7d', 'resource_diversity', 'days_active_week', 
        'click_trend', 'forum_participation', 'cumulative_score', 'submission_lag_days',
        'submission_rate', 'score_trend', 'studied_credits', 'num_of_prev_attempts'
    ]
    
    for client in ['A', 'B', 'C', 'D']:
        client_mask = df['client'] == client
        for col in continuous_features:
            min_val = df.loc[client_mask, col].min()
            max_val = df.loc[client_mask, col].max()
            if max_val > min_val:
                df.loc[client_mask, col] = (df.loc[client_mask, col] - min_val) / (max_val - min_val)
            else:
                df.loc[client_mask, col] = 0.0

    print("Data preparation complete.")
    return df

def split_client_data(df, client_id):
    client_df = df[df['client'] == client_id].copy()
    
    # Weeks 1 to 20 (0 to 19 in 0-indexed approx) -> training
    # Weeks 21 to 26 (20 to 25 approx) -> local validation
    train_df = client_df[client_df['week'] <= 20]
    val_df = client_df[(client_df['week'] > 20) & (client_df['week'] <= 26)]
    
    return train_df, val_df
