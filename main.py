import os
import sys
import logging
from src.data_engineering.preprocessor import DataPreprocessor

# Configure root logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("PipelineOrchestrator")

RAW_DATA_PATH = os.path.join('data', 'rawdata', 'niaaa_apparent_per_capita_consumption_1977_2023.csv')
PROCESSED_DATA_PATH = os.path.join('data', 'processed', 'cleaned_consumption.csv')

def execute_batch_pipeline():
    """
    Executes the initial data ingestion and cleaning logic. 
    This primes the filesystem for Streamlit and subsequent modeling.
    """
    logger.info("Initializing Data Pipeline Execution...")
    
    if not os.path.exists(RAW_DATA_PATH):
        logger.error(f"Raw data file missing at {RAW_DATA_PATH}. Ensure the dataset is downloaded before orchestration.")
        sys.exit(1)
        
    try:
        preprocessor = DataPreprocessor(RAW_DATA_PATH, PROCESSED_DATA_PATH)
        df = preprocessor.run_pipeline()
        logger.info(f"Pipeline executed successfully. Processed shape: {df.shape}")
        
    except Exception as e:
        logger.error(f"Pipeline orchestration halted due to fatal error: {str(e)}")
        sys.exit(1)
        
    logger.info("Batch Pipeline complete. System is ready for application deployment.")

if __name__ == "__main__":
    execute_batch_pipeline()
    # Can scale here by calling ForecastEngine, AnomalyDetector for scheduled batch sweeps overnight.
