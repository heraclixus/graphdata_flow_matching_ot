"""
Optimal Transport utilities for Flow Matching.

Based on the torchcfm library (https://github.com/atong01/conditional-flow-matching).
"""
try:
    from .optimal_transport import OTPlanSampler, wasserstein
    from .conditional_flow_matching import (
        ConditionalFlowMatcher,
        ExactOptimalTransportConditionalFlowMatcher,
        SchrodingerBridgeConditionalFlowMatcher,
        TargetConditionalFlowMatcher,
        VariancePreservingConditionalFlowMatcher,
    )
except ImportError as e:
    import warnings
    warnings.warn(f"OT modules not fully available. Install POT: pip install POT. Error: {e}")
