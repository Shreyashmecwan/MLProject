import sys
from dataclasses import dataclass

import numpy as np 
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
import os

from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join("artifacts", "preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config=DataTransformationConfig()

    def get_data_transformer_object(self):
        '''
        This function si responsible for data trnasformation
        
        '''
        try:
            # The ingested student dataset has numeric columns (including
            # integer-coded categories), so derive the feature list from the
            # frame instead of assuming the unrelated exam-scores schema.
            numerical_columns = [
                "Age",
                "Gender",
                "Ethnicity",
                "ParentalEducation",
                "StudyTimeWeekly",
                "Absences",
                "Tutoring",
                "ParentalSupport",
                "Extracurricular",
                "Sports",
                "Music",
                "Volunteering",
            ]

            num_pipeline= Pipeline(
                steps=[
                ("imputer",SimpleImputer(strategy="median")),
                ("scaler",StandardScaler())

                ]
            )

            logging.info(f"Numerical columns: {numerical_columns}")

            preprocessor=ColumnTransformer(
                [("num_pipeline", num_pipeline, numerical_columns)]


            )

            return preprocessor
        
        except Exception as e:
            raise CustomException(e,sys)
        
    def initiate_data_transformation(self,train_path,test_path):

        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)

            logging.info("Read train and test data completed")

            logging.info("Obtaining preprocessing object")

            preprocessing_obj=self.get_data_transformer_object()

            # GradeClass is the outcome in the dataset used by data ingestion.
            # GPA is omitted because it directly determines the grade class.
            target_column_name = "GradeClass"
            excluded_feature_columns = ["StudentID", "GPA"]

            missing_columns = [
                column
                for column in [target_column_name, *excluded_feature_columns]
                if column not in train_df.columns or column not in test_df.columns
            ]
            if missing_columns:
                raise ValueError(
                    f"Input datasets are missing required columns: {missing_columns}"
                )

            input_feature_train_df = train_df.drop(
                columns=[target_column_name, *excluded_feature_columns]
            )
            target_feature_train_df=train_df[target_column_name]

            input_feature_test_df = test_df.drop(
                columns=[target_column_name, *excluded_feature_columns]
            )
            target_feature_test_df=test_df[target_column_name]

            logging.info(
                f"Applying preprocessing object on training dataframe and testing dataframe."
            )

            input_feature_train_arr=preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr=preprocessing_obj.transform(input_feature_test_df)

            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logging.info(f"Saved preprocessing object.")

            save_object(

                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj

            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
        except Exception as e:
            raise CustomException(e,sys)

from src.components.data_ingestion import DataIngestion
if __name__=="__main__":
    obj=DataIngestion()
    train_data,test_data=obj.initiate_data_ingestion()

    data_transformation=DataTransformation()
    train_arr,test_arr,_=data_transformation.initiate_data_transformation(train_data,test_data)

    
