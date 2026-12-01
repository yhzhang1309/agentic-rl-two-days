"""verl v0.6.1 adapter. The calculator never receives a ground truth."""
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse
from agentic_rl.calculator import tool_result


class CalculatorTool(BaseTool):
    async def execute(self, instance_id, parameters, **kwargs):
        text, ok = tool_result(parameters)
        # Tool success is a diagnostic, never a task reward.
        return ToolResponse(text=text), 0.0, {"calculator_ok": float(ok)}
