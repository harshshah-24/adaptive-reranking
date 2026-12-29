import os
import sys
import pytest
from rerank.cli import smoke


@pytest.mark.skipif(sys.platform != "linux", reason="Full runtime uses Linux in Colab")
def test_native_stack():
    import torch

    smoke()
    if os.getenv("RERANK_REQUIRE_GPU") == "1":
        assert torch.cuda.is_available()
        assert torch.ones(2, device="cuda").sum().item() == 2
    import faiss

    faiss.omp_set_num_threads(2)
    assert faiss.omp_get_max_threads() == 2
