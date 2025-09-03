"""Shared pytest fixtures for testing infrastructure."""
import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock
import pytest


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    config = Mock()
    config.batch_size = 32
    config.learning_rate = 0.001
    config.epochs = 10
    config.device = "cpu"
    config.model_name = "test_model"
    config.output_dir = "/tmp/test_output"
    return config


@pytest.fixture
def sample_data():
    """Sample data for testing dataset operations."""
    return {
        "texts": ["Hello world", "Test sentence", "Another example"],
        "locations": [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)],
        "labels": [0, 1, 0]
    }


@pytest.fixture
def mock_model():
    """Mock model for testing model operations."""
    model = Mock()
    model.eval.return_value = None
    model.train.return_value = None
    model.parameters.return_value = []
    return model


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing text processing."""
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    tokenizer.decode.return_value = "mock decoded text"
    tokenizer.vocab_size = 30000
    return tokenizer


@pytest.fixture
def sample_tensor():
    """Sample tensor for testing tensor operations."""
    try:
        import torch
        return torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
    except ImportError:
        pytest.skip("PyTorch not available")


@pytest.fixture
def cleanup_files():
    """Fixture to cleanup test files after test completion."""
    files_to_cleanup = []
    
    def add_file(filepath):
        files_to_cleanup.append(filepath)
    
    yield add_file
    
    for filepath in files_to_cleanup:
        if os.path.exists(filepath):
            if os.path.isfile(filepath):
                os.remove(filepath)
            elif os.path.isdir(filepath):
                shutil.rmtree(filepath)


@pytest.fixture(scope="session")
def test_data_dir():
    """Session-scoped fixture for test data directory."""
    test_dir = Path(__file__).parent / "test_data"
    test_dir.mkdir(exist_ok=True)
    yield test_dir


@pytest.fixture
def mock_yaml_config():
    """Mock YAML configuration for testing."""
    return {
        "model": {
            "name": "test_model",
            "hidden_size": 768,
            "num_layers": 12
        },
        "training": {
            "batch_size": 16,
            "learning_rate": 2e-5,
            "epochs": 3
        },
        "data": {
            "train_path": "/path/to/train",
            "val_path": "/path/to/val",
            "test_path": "/path/to/test"
        }
    }