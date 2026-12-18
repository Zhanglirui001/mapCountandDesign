"""Qt adapters that project the workspace core into the GUI.

Adapters own Qt objects and marshalling only; authoritative state stays in
`application.workspace`.
"""

from .ai_statistics import AIStatisticsViewState, WorkspaceAIStatisticsViewModel

__all__ = ["AIStatisticsViewState", "WorkspaceAIStatisticsViewModel"]
