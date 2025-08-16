"""
LogHub Dataset Downloader

Automatically downloads and processes datasets from LogHub repository
"""

import os
import requests
import zipfile
import tarfile
import pandas as pd
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import logging
from tqdm import tqdm
import hashlib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LogHubDownloader:
    """
    Downloads and processes LogHub datasets
    """
    
    # LogHub dataset URLs (from the repository)
    DATASET_URLS = {
        'hdfs_v1': 'https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1',
        'hdfs_v2': 'https://zenodo.org/records/8196385/files/HDFS_v2.zip?download=1',
        'hdfs_v3': 'https://zenodo.org/records/8196385/files/HDFS_v3_TraceBench.zip?download=1',
        'openstack': 'https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1',
        'bgl': 'https://zenodo.org/records/8196385/files/BGL.zip?download=1',
        'spark': 'https://zenodo.org/records/8196385/files/Spark.tar.gz?download=1',
        'zookeeper': 'https://zenodo.org/records/8196385/files/Zookeeper.tar.gz?download=1',
        'windows': 'https://zenodo.org/records/8196385/files/Windows.tar.gz?download=1',
        'linux': 'https://zenodo.org/records/8196385/files/Linux.tar.gz?download=1',
        'mac': 'https://zenodo.org/records/8196385/files/Mac.tar.gz?download=1',
        'android_v1': 'https://zenodo.org/records/8196385/files/Android_v1.zip?download=1',
        'android_v2': 'https://zenodo.org/records/8196385/files/Android_v2.zip?download=1',
        'healthapp': 'https://zenodo.org/records/8196385/files/HealthApp.tar.gz?download=1',
        'apache': 'https://zenodo.org/records/8196385/files/Apache.tar.gz?download=1',
        'openssh': 'https://zenodo.org/records/8196385/files/SSH.tar.gz?download=1',
        'proxifier': 'https://zenodo.org/records/8196385/files/Proxifier.tar.gz?download=1',
        'hadoop': 'https://zenodo.org/records/8196385/files/Hadoop.zip?download=1',
        'hpc': 'https://zenodo.org/records/8196385/files/HPC.zip?download=1',
        'thunderbird': 'https://zenodo.org/records/8196385/files/Thunderbird.tar.gz?download=1'
    }
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.data_dir / "raw").mkdir(exist_ok=True)
        (self.data_dir / "processed").mkdir(exist_ok=True)
        (self.data_dir / "models").mkdir(exist_ok=True)
    
    def download_dataset(self, dataset_name: str, force_download: bool = False) -> str:
        """
        Download a specific dataset from LogHub
        
        Args:
            dataset_name: Name of the dataset to download
            force_download: Force re-download even if file exists
            
        Returns:
            Path to the downloaded file
        """
        if dataset_name not in self.DATASET_URLS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(self.DATASET_URLS.keys())}")
        
        url = self.DATASET_URLS[dataset_name]
        filename = url.split('/')[-1].split('?')[0]
        filepath = self.data_dir / "raw" / filename
        
        # Check if file already exists
        if filepath.exists() and not force_download:
            logger.info(f"Dataset {dataset_name} already exists at {filepath}")
            return str(filepath)
        
        logger.info(f"Downloading {dataset_name} from {url}")
        
        try:
            # Download with progress bar
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filepath, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=dataset_name) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            logger.info(f"Successfully downloaded {dataset_name} to {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to download {dataset_name}: {e}")
            if filepath.exists():
                filepath.unlink()  # Remove partial download
            raise
    
    def extract_dataset(self, filepath: str, extract_dir: Optional[str] = None) -> str:
        """
        Extract a downloaded dataset
        
        Args:
            filepath: Path to the compressed file
            extract_dir: Directory to extract to (default: same as file)
            
        Returns:
            Path to the extracted directory
        """
        filepath = Path(filepath)
        
        if extract_dir is None:
            extract_dir = filepath.parent / filepath.stem
        else:
            extract_dir = Path(extract_dir)
        
        extract_dir.mkdir(exist_ok=True)
        
        logger.info(f"Extracting {filepath} to {extract_dir}")
        
        try:
            if filepath.suffix == '.zip':
                with zipfile.ZipFile(filepath, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
            elif filepath.suffix == '.tar.gz' or filepath.suffix == '.tgz':
                with tarfile.open(filepath, 'r:gz') as tar_ref:
                    tar_ref.extractall(extract_dir)
            else:
                raise ValueError(f"Unsupported file format: {filepath.suffix}")
            
            logger.info(f"Successfully extracted to {extract_dir}")
            return str(extract_dir)
            
        except Exception as e:
            logger.error(f"Failed to extract {filepath}: {e}")
            raise
    
    def get_dataset_info(self, dataset_name: str) -> Dict:
        """
        Get information about a dataset
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with dataset information
        """
        info = {
            'hdfs_v1': {
                'description': 'HDFS distributed file system log',
                'size': '1.47 GiB',
                'entries': '11,175,629',
                'anomalies': 'Labeled',
                'duration': '38.7 hours'
            },
            'hdfs_v2': {
                'description': 'HDFS distributed file system log',
                'size': '16.06 GiB',
                'entries': '71,118,073',
                'anomalies': 'N.A.',
                'duration': 'N.A.'
            },
            'openstack': {
                'description': 'OpenStack infrastructure log',
                'size': '58.61 MiB',
                'entries': '207,820',
                'anomalies': 'Labeled',
                'duration': 'N.A.'
            },
            'bgl': {
                'description': 'Blue Gene/L supercomputer log',
                'size': '708.76 MiB',
                'entries': '4,747,963',
                'anomalies': 'Labeled',
                'duration': '214.7 days'
            },
            'spark': {
                'description': 'Spark job log',
                'size': '2.75 GiB',
                'entries': '33,236,604',
                'anomalies': 'N.A.',
                'duration': 'N.A.'
            }
        }
        
        return info.get(dataset_name, {
            'description': 'Unknown dataset',
            'size': 'Unknown',
            'entries': 'Unknown',
            'anomalies': 'Unknown',
            'duration': 'Unknown'
        })
    
    def load_hdfs_dataset(self, version: str = 'v1') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load HDFS dataset with labels
        
        Args:
            version: Dataset version ('v1', 'v2', or 'v3')
            
        Returns:
            Tuple of (log_data, labels)
        """
        dataset_name = f'hdfs_{version}'
        
        # Download if not exists
        filepath = self.download_dataset(dataset_name)
        extract_dir = self.extract_dataset(filepath)
        
        # Load data based on version
        if version == 'v1':
            return self._load_hdfs_v1(extract_dir)
        elif version == 'v2':
            return self._load_hdfs_v2(extract_dir)
        elif version == 'v3':
            return self._load_hdfs_v3(extract_dir)
        else:
            raise ValueError(f"Unsupported HDFS version: {version}")
    
    def _load_hdfs_v1(self, extract_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load HDFS v1 dataset"""
        extract_path = Path(extract_dir)
        
        # Find log files
        log_files = list(extract_path.rglob("*.log"))
        if not log_files:
            raise FileNotFoundError(f"No log files found in {extract_dir}")
        
        # Load logs
        logs = []
        for log_file in log_files:
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line_num, line in enumerate(f, 1):
                    if line.strip():
                        logs.append({
                            'line_id': line_num,
                            'content': line.strip(),
                            'file': log_file.name
                        })
        
        log_df = pd.DataFrame(logs)
        
        # Load labels if available
        label_files = list(extract_path.rglob("*anomaly*"))
        labels_df = None
        
        if label_files:
            # This would need to be adapted based on the actual label format
            logger.info(f"Found label files: {label_files}")
            # labels_df = pd.read_csv(label_files[0])
        
        return log_df, labels_df
    
    def _load_hdfs_v2(self, extract_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load HDFS v2 dataset"""
        # Similar to v1 but with different structure
        return self._load_hdfs_v1(extract_dir)
    
    def _load_hdfs_v3(self, extract_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load HDFS v3 dataset (TraceBench)"""
        # Similar to v1 but with different structure
        return self._load_hdfs_v1(extract_dir)
    
    def load_openstack_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load OpenStack dataset with labels"""
        filepath = self.download_dataset('openstack')
        extract_dir = self.extract_dataset(filepath)
        
        # Load OpenStack logs
        extract_path = Path(extract_dir)
        log_files = list(extract_path.rglob("*.log"))
        
        logs = []
        for log_file in log_files:
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line_num, line in enumerate(f, 1):
                    if line.strip():
                        logs.append({
                            'line_id': line_num,
                            'content': line.strip(),
                            'file': log_file.name
                        })
        
        log_df = pd.DataFrame(logs)
        
        # Load labels if available
        label_files = list(extract_path.rglob("*anomaly*"))
        labels_df = None
        
        if label_files:
            logger.info(f"Found label files: {label_files}")
        
        return log_df, labels_df
    
    def download_all_datasets(self, force_download: bool = False) -> Dict[str, str]:
        """
        Download all available datasets
        
        Args:
            force_download: Force re-download even if files exist
            
        Returns:
            Dictionary mapping dataset names to file paths
        """
        downloaded = {}
        
        for dataset_name in self.DATASET_URLS.keys():
            try:
                filepath = self.download_dataset(dataset_name, force_download)
                downloaded[dataset_name] = filepath
                logger.info(f"Downloaded {dataset_name}")
            except Exception as e:
                logger.error(f"Failed to download {dataset_name}: {e}")
        
        return downloaded
    
    def get_available_datasets(self) -> List[str]:
        """Get list of available datasets"""
        return list(self.DATASET_URLS.keys())
    
    def get_downloaded_datasets(self) -> List[str]:
        """Get list of already downloaded datasets"""
        downloaded = []
        raw_dir = self.data_dir / "raw"
        
        for dataset_name in self.DATASET_URLS.keys():
            filename = self.DATASET_URLS[dataset_name].split('/')[-1].split('?')[0]
            if (raw_dir / filename).exists():
                downloaded.append(dataset_name)
        
        return downloaded
    
    def cleanup_downloads(self, keep_processed: bool = True):
        """
        Clean up downloaded files to save space
        
        Args:
            keep_processed: Keep processed data files
        """
        raw_dir = self.data_dir / "raw"
        
        for file_path in raw_dir.glob("*"):
            if file_path.is_file():
                file_path.unlink()
                logger.info(f"Removed {file_path}")
        
        if not keep_processed:
            processed_dir = self.data_dir / "processed"
            for file_path in processed_dir.glob("*"):
                if file_path.is_file():
                    file_path.unlink()
                    logger.info(f"Removed {file_path}")


def main():
    """Example usage of LogHubDownloader"""
    downloader = LogHubDownloader()
    
    # Download HDFS v1 dataset (recommended for MVP)
    print("Downloading HDFS v1 dataset...")
    try:
        log_df, labels_df = downloader.load_hdfs_dataset('v1')
        print(f"Loaded {len(log_df)} log entries")
        print(f"Sample log entry: {log_df.iloc[0]['content'][:100]}...")
        
        if labels_df is not None:
            print(f"Loaded {len(labels_df)} labels")
        
        # Save processed data
        processed_dir = downloader.data_dir / "processed"
        log_df.to_csv(processed_dir / "hdfs_v1_logs.csv", index=False)
        if labels_df is not None:
            labels_df.to_csv(processed_dir / "hdfs_v1_labels.csv", index=False)
        
        print("Dataset processing completed!")
        
    except Exception as e:
        print(f"Error processing dataset: {e}")


if __name__ == "__main__":
    main()
