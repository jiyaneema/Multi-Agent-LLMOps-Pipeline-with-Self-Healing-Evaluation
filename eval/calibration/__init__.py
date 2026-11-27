"""Calibration harness for the ``answer_relevancy`` pass bar.

Deliberately outside ``agents`` and ``pipeline``: nothing here may influence a
scored run. The harness reads production configuration (judge model, embedder,
thresholds) and never writes it, so a calibration session cannot silently
change the behaviour it was convened to measure.
"""
