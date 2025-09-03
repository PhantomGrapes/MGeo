"""Validation tests for testing infrastructure setup."""
import pytest
import sys
from pathlib import Path


def test_python_version():
    """Test that Python version is compatible."""
    assert sys.version_info >= (3, 8), "Python 3.8+ required"


def test_pytest_markers():
    """Test that custom pytest markers are available."""
    import pytest
    
    # These should not raise errors when used
    pytest.mark.unit
    pytest.mark.integration
    pytest.mark.slow


def test_project_structure():
    """Test that project structure is correct."""
    project_root = Path(__file__).parent.parent
    
    # Check main directories exist
    assert (project_root / "dataset").exists()
    assert (project_root / "models").exists()
    assert (project_root / "optim").exists()
    assert (project_root / "scheduler").exists()
    
    # Check test directories exist
    assert (project_root / "tests").exists()
    assert (project_root / "tests" / "unit").exists()
    assert (project_root / "tests" / "integration").exists()


def test_conftest_fixtures(temp_dir, mock_config, sample_data):
    """Test that conftest fixtures are working."""
    # Test temp_dir fixture
    assert temp_dir.exists()
    assert temp_dir.is_dir()
    
    # Test mock_config fixture
    assert hasattr(mock_config, "batch_size")
    assert mock_config.batch_size == 32
    
    # Test sample_data fixture
    assert "texts" in sample_data
    assert "locations" in sample_data
    assert "labels" in sample_data
    assert len(sample_data["texts"]) == 3


@pytest.mark.unit
def test_unit_marker():
    """Test unit marker functionality."""
    assert True


@pytest.mark.integration
def test_integration_marker():
    """Test integration marker functionality."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test slow marker functionality."""
    assert True


def test_mock_objects(mock_model, mock_tokenizer, mock_yaml_config):
    """Test that mock objects are properly configured."""
    # Test mock model
    assert hasattr(mock_model, "eval")
    assert hasattr(mock_model, "train")
    assert hasattr(mock_model, "parameters")
    
    # Test mock tokenizer
    assert mock_tokenizer.vocab_size == 30000
    assert mock_tokenizer.encode([]) == [1, 2, 3, 4, 5]
    
    # Test mock yaml config
    assert "model" in mock_yaml_config
    assert "training" in mock_yaml_config
    assert "data" in mock_yaml_config


def test_cleanup_fixture(cleanup_files, temp_dir):
    """Test that cleanup fixture works."""
    test_file = temp_dir / "test_cleanup.txt"
    test_file.write_text("test content")
    
    cleanup_files(str(test_file))
    assert test_file.exists()  # Should exist during test


def test_imports_available():
    """Test that required testing modules can be imported."""
    try:
        import pytest
        import unittest.mock
        import tempfile
        import pathlib
        assert True
    except ImportError as e:
        pytest.fail(f"Required testing module not available: {e}")


class TestInfrastructureClass:
    """Test class to validate pytest class discovery."""
    
    def test_class_method(self):
        """Test method within test class."""
        assert True
        
    def test_another_class_method(self, mock_config):
        """Test method with fixture injection."""
        assert mock_config.learning_rate == 0.001