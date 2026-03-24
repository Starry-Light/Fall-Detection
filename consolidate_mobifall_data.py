#!/usr/bin/env python3
"""
MobiFall Dataset Consolidation Script
=====================================
This script processes the MobiFall v2.0 dataset and creates consolidated CSV files
for exploratory data analysis focused on fall detection.

Output files:
1. mobifall_master_dataset.csv - All sensor data with metadata
2. subject_demographics.csv - Subject information
3. activity_mapping.csv - Activity codes and descriptions
"""

import os
import pandas as pd
import numpy as np
import re
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MobiFallDataProcessor:
    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)
        self.master_data = []
        
        # Activity mappings from readme
        self.adl_activities = {
            'STD': {'name': 'Standing', 'description': 'Standing with subtle movements', 'duration': '5m'},
            'WAL': {'name': 'Walking', 'description': 'Normal walking', 'duration': '5m'},
            'JOG': {'name': 'Jogging', 'description': 'Jogging', 'duration': '30s'},
            'JUM': {'name': 'Jumping', 'description': 'Continuous jumping', 'duration': '30s'},
            'STU': {'name': 'Stairs up', 'description': 'Stairs up (10 stairs)', 'duration': '10s'},
            'STN': {'name': 'Stairs down', 'description': 'Stairs down (10 stairs)', 'duration': '10s'},
            'SCH': {'name': 'Sit chair', 'description': 'Sitting on a chair', 'duration': '6s'},
            'CSI': {'name': 'Car-step in', 'description': 'Step in a car', 'duration': '6s'},
            'CSO': {'name': 'Car-step out', 'description': 'Step out a car', 'duration': '6s'}
        }
        
        self.fall_activities = {
            'FOL': {'name': 'Forward-lying', 'description': 'Fall Forward from standing, use of hands to dampen fall', 'duration': '10s'},
            'FKL': {'name': 'Front-knees-lying', 'description': 'Fall forward from standing, first impact on knees', 'duration': '10s'},
            'BSC': {'name': 'Back-sitting-chair', 'description': 'Fall backward while trying to sit on a chair', 'duration': '10s'},
            'SDL': {'name': 'Sideward-lying', 'description': 'Fall sidewards from standing, bending legs', 'duration': '10s'}
        }
        
        # Subject demographics from readme
        self.subjects = {
            1: {'age': 32, 'height': 180, 'weight': 85, 'gender': 'M'},
            2: {'age': 26, 'height': 169, 'weight': 64, 'gender': 'M'},
            3: {'age': 26, 'height': 164, 'weight': 55, 'gender': 'F'},
            4: {'age': 32, 'height': 186, 'weight': 93, 'gender': 'M'},
            5: {'age': 36, 'height': 160, 'weight': 50, 'gender': 'F'},
            6: {'age': 22, 'height': 172, 'weight': 62, 'gender': 'F'},
            7: {'age': 25, 'height': 189, 'weight': 80, 'gender': 'M'},
            8: {'age': 22, 'height': 183, 'weight': 93, 'gender': 'M'},
            9: {'age': 30, 'height': 177, 'weight': 102, 'gender': 'M'},
            10: {'age': 26, 'height': 170, 'weight': 90, 'gender': 'F'},
            11: {'age': 26, 'height': 168, 'weight': 80, 'gender': 'F'},
            12: {'age': 29, 'height': 178, 'weight': 83, 'gender': 'M'},
            13: {'age': 24, 'height': 177, 'weight': 62, 'gender': 'M'},
            14: {'age': 24, 'height': 178, 'weight': 85, 'gender': 'M'},
            15: {'age': 25, 'height': 173, 'weight': 82, 'gender': 'M'},
            16: {'age': 27, 'height': 172, 'weight': 56, 'gender': 'F'},
            17: {'age': 25, 'height': 173, 'weight': 67, 'gender': 'M'},
            18: {'age': 25, 'height': 176, 'weight': 73, 'gender': 'M'},
            19: {'age': 25, 'height': 161, 'weight': 63, 'gender': 'F'},
            20: {'age': 26, 'height': 178, 'weight': 71, 'gender': 'M'},
            21: {'age': 25, 'height': 180, 'weight': 70, 'gender': 'M'},
            29: {'age': 27, 'height': 186, 'weight': 103, 'gender': 'M'},
            30: {'age': 47, 'height': 172, 'weight': 90, 'gender': 'M'},
            31: {'age': 27, 'height': 170, 'weight': 75, 'gender': 'M'}
        }
    
    def parse_filename(self, filename):
        """Parse filename to extract activity, sensor, subject, trial info"""
        pattern = r'([A-Z]{3})_([a-z]+)_(\d+)_(\d+)\.txt'
        match = re.match(pattern, filename)
        if match:
            activity_code, sensor_type, subject_id, trial_no = match.groups()
            return {
                'activity_code': activity_code,
                'sensor_type': sensor_type,
                'subject_id': int(subject_id),
                'trial_no': int(trial_no)
            }
        return None
    
    def parse_sensor_file(self, file_path):
        """Parse individual sensor file and extract data"""
        try:
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            # Find @DATA line
            data_start = None
            for i, line in enumerate(lines):
                if line.strip() == '@DATA':
                    data_start = i + 1
                    break
            
            if data_start is None:
                logger.warning(f"No @DATA section found in {file_path}")
                return None
            
            # Parse data lines
            data_rows = []
            for line in lines[data_start:]:
                line = line.strip()
                if line and not line.startswith('#'):
                    parts = [part.strip() for part in line.split(',')]
                    if len(parts) >= 4:  # timestamp + 3 sensor values
                        try:
                            timestamp = int(parts[0])
                            values = [float(parts[i]) for i in range(1, 4)]
                            data_rows.append([timestamp] + values)
                        except ValueError:
                            continue
            
            return data_rows
            
        except Exception as e:
            logger.error(f"Error parsing {file_path}: {e}")
            return None
    
    def process_all_files(self):
        """Process all sensor files in the dataset"""
        logger.info("Starting to process all sensor files...")
        
        file_count = 0
        total_rows = 0
        
        # Get all .txt files except Readme.txt
        pattern = "**/*.txt"
        for file_path in self.dataset_path.glob(pattern):
            if file_path.name == 'Readme.txt':
                continue
            
            file_info = self.parse_filename(file_path.name)
            if not file_info:
                logger.warning(f"Could not parse filename: {file_path.name}")
                continue
            
            # Determine if it's a fall or ADL
            activity_code = file_info['activity_code']
            is_fall = activity_code in self.fall_activities
            activity_type = 'FALL' if is_fall else 'ADL'
            
            # Get activity details
            activity_dict = self.fall_activities if is_fall else self.adl_activities
            activity_info = activity_dict.get(activity_code, {})
            
            # Parse sensor data
            sensor_data = self.parse_sensor_file(file_path)
            if sensor_data is None:
                continue
            
            # Get subject demographics
            subject_id = file_info['subject_id']
            subject_info = self.subjects.get(subject_id, {})
            
            # Create rows for master dataset
            for timestamp, x, y, z in sensor_data:
                row = {
                    'filename': file_path.name,
                    'subject_id': subject_id,
                    'age': subject_info.get('age', None),
                    'height': subject_info.get('height', None),
                    'weight': subject_info.get('weight', None),
                    'gender': subject_info.get('gender', None),
                    'activity_code': activity_code,
                    'activity_name': activity_info.get('name', activity_code),
                    'activity_type': activity_type,
                    'is_fall': is_fall,
                    'sensor_type': file_info['sensor_type'],
                    'trial_no': file_info['trial_no'],
                    'timestamp_ns': timestamp,
                    'x': x,
                    'y': y,
                    'z': z,
                    'file_path': str(file_path.relative_to(self.dataset_path))
                }
                self.master_data.append(row)
                total_rows += 1
            
            file_count += 1
            if file_count % 100 == 0:
                logger.info(f"Processed {file_count} files, {total_rows} total rows")
        
        logger.info(f"Completed processing {file_count} files with {total_rows} total rows")
    
    def create_master_csv(self, output_path='mobifall_master_dataset.csv'):
        """Create master CSV file with all data"""
        logger.info(f"Creating master CSV: {output_path}")
        
        df = pd.DataFrame(self.master_data)
        
        # Add some derived features for analysis
        df['magnitude'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)
        df['timestamp_s'] = df['timestamp_ns'] / 1e9
        
        # Sort by subject, activity, sensor, trial, timestamp
        df = df.sort_values(['subject_id', 'activity_code', 'sensor_type', 'trial_no', 'timestamp_ns'])
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        logger.info(f"Master dataset saved: {output_path} ({len(df)} rows)")
        
        return df
    
    def create_summary_csvs(self):
        """Create summary CSV files"""
        
        # Subject demographics CSV
        subjects_data = []
        for subject_id, info in self.subjects.items():
            subjects_data.append({
                'subject_id': subject_id,
                'age': info['age'],
                'height': info['height'],
                'weight': info['weight'],
                'gender': info['gender']
            })
        
        subjects_df = pd.DataFrame(subjects_data)
        subjects_df.to_csv('subject_demographics.csv', index=False)
        logger.info("Subject demographics saved: subject_demographics.csv")
        
        # Activity mapping CSV
        activities_data = []
        
        # Add ADL activities
        for code, info in self.adl_activities.items():
            activities_data.append({
                'activity_code': code,
                'activity_name': info['name'],
                'activity_type': 'ADL',
                'is_fall': False,
                'description': info['description'],
                'duration': info['duration']
            })
        
        # Add FALL activities
        for code, info in self.fall_activities.items():
            activities_data.append({
                'activity_code': code,
                'activity_name': info['name'],
                'activity_type': 'FALL',
                'is_fall': True,
                'description': info['description'],
                'duration': info['duration']
            })
        
        activities_df = pd.DataFrame(activities_data)
        activities_df.to_csv('activity_mapping.csv', index=False)
        logger.info("Activity mapping saved: activity_mapping.csv")
        
        return subjects_df, activities_df

def main():
    """Main function to run the data consolidation"""
    dataset_path = r"c:\Users\irfan\ML Material\mobifall\MobiFall_Dataset_v2.0"
    
    logger.info("Starting MobiFall Dataset Consolidation...")
    logger.info(f"Dataset path: {dataset_path}")
    
    # Create processor and run
    processor = MobiFallDataProcessor(dataset_path)
    
    # Process all files
    processor.process_all_files()
    
    # Create output files
    master_df = processor.create_master_csv()
    subjects_df, activities_df = processor.create_summary_csvs()
    
    # Print summary statistics
    logger.info("\n" + "="*50)
    logger.info("CONSOLIDATION SUMMARY")
    logger.info("="*50)
    logger.info(f"Total data points: {len(master_df):,}")
    logger.info(f"Unique subjects: {master_df['subject_id'].nunique()}")
    logger.info(f"Unique activities: {master_df['activity_code'].nunique()}")
    logger.info(f"Sensor types: {master_df['sensor_type'].unique()}")
    logger.info(f"Fall data points: {len(master_df[master_df['is_fall'] == True]):,}")
    logger.info(f"ADL data points: {len(master_df[master_df['is_fall'] == False]):,}")
    logger.info("="*50)
    
    print("\nFiles created:")
    print("- mobifall_master_dataset.csv")
    print("- subject_demographics.csv") 
    print("- activity_mapping.csv")
    print("\nReady for EDA analysis!")

if __name__ == "__main__":
    main()
