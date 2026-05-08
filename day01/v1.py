import os
import re
import requests
from openai import OpenAI
from tavily import TavilyClient

# =========================
# 1. Agent 系统提示词
# =========================
AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对 Thought 和 Action：

Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]

Action 的格式必须是以下之一：
1. 调用工具：function_name(arg_name="arg_value")
2. 结束任务：Finish[最终答案]

# 重要提示:
- 每次只输出一对 Thought-Action
- Action 必须在同一行，不要换行
- 当收集到足够信息可以回答用户问题时，必须使用 Action: Finish[最终答案] 格式结束

请开始吧！
"""


# =========================
# 2. 工具层
# =========================
def get_weather(city: str) -> str:
    """
    查询指定城市天气。
    """
    url = f"https://wttr.in/{city}?format=j1"

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data = response.json()

        current_condition = data["current_condition"][0]
        weather_desc = current_condition["weatherDesc"][0]["value"]
        temp_c = current_condition["temp_C"]

        return f"{city}当前天气:{weather_desc}，气温{temp_c}摄氏度"

    except requests.exceptions.RequestException as e:
        return f"错误: 查询天气时遇到网络问题 - {e}"
    except (KeyError, IndexError, ValueError) as e:
        return f"错误: 解析天气数据失败 - {e}"


def get_attraction(city: str, weather: str) -> str:
    """
    根据城市和天气搜索景点推荐。
    需要提前配置环境变量 TAVILY_API_KEY。
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "错误: 未配置 TAVILY_API_KEY 环境变量。"

    tavily = TavilyClient(api_key=api_key)
    query = f"{city} 在 {weather} 天气下适合去的旅游景点推荐及理由"

    try:
        response = tavily.search(
            query=query,
            search_depth="basic",
            include_answer=True,
        )

        if response.get("answer"):
            return response["answer"]

        results = response.get("results", [])
        if not results:
            return "抱歉，没有找到相关的旅游景点推荐。"

        formatted_results = []
        for result in results:
            title = result.get("title", "无标题")
            content = result.get("content", "无内容")
            formatted_results.append(f"- {title}: {content}")

        return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted_results)

    except Exception as e:
        return f"错误: 执行 Tavily 搜索时出现问题 - {e}"


AVAILABLE_TOOLS = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
}


# =========================
# 3. LLM 客户端
# =========================
class OpenAICompatibleClient:
    """
    一个兼容 OpenAI 接口风格的 LLM 客户端。
    """
    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, system_prompt: str) -> str:
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"错误: 调用语言模型服务时出错 - {e}"


# =========================
# 4. Agent 主体
# =========================
class TravelAgent:
    def __init__(self, llm: OpenAICompatibleClient, max_steps: int = 5):
        self.llm = llm
        self.max_steps = max_steps
        self.prompt_history = []

    def _truncate_to_single_step(self, llm_output: str) -> str:
        """
        防止模型一次输出多组 Thought/Action。
        """
        match = re.search(
            r"(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)",
            llm_output,
            re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        return llm_output.strip()

    def _parse_action(self, llm_output: str) -> str | None:
        action_match = re.search(r"Action:\s*(.*)", llm_output, re.DOTALL)
        if not action_match:
            return None
        return action_match.group(1).strip()

    def _parse_tool_call(self, action_str: str):
        """
        解析形如:
        get_weather(city="北京")
        """
        tool_match = re.search(r"(\w+)\((.*)\)", action_str)
        if not tool_match:
            return None, None

        tool_name = tool_match.group(1)
        args_str = tool_match.group(2)

        kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))
        return tool_name, kwargs

    def run(self, user_prompt: str) -> str:
        self.prompt_history = [f"用户请求: {user_prompt}"]

        print(f"用户输入: {user_prompt}")
        print("=" * 50)

        for step in range(self.max_steps):
            print(f"--- 循环 {step + 1} ---")

            full_prompt = "\n".join(self.prompt_history)

            llm_output = self.llm.generate(
                prompt=full_prompt,
                system_prompt=AGENT_SYSTEM_PROMPT
            )
            llm_output = self._truncate_to_single_step(llm_output)

            print("模型输出:")
            print(llm_output)
            print()

            self.prompt_history.append(llm_output)

            action_str = self._parse_action(llm_output)
            if action_str is None:
                observation = "错误: 未能解析到 Action 字段。请严格输出 Thought 和 Action。"
                observation_str = f"Observation: {observation}"
                print(observation_str)
                print("=" * 50)
                self.prompt_history.append(observation_str)
                continue

            if action_str.startswith("Finish"):
                finish_match = re.match(r"Finish\[(.*)\]", action_str, re.DOTALL)
                if finish_match:
                    final_answer = finish_match.group(1).strip()
                    print(f"任务完成，最终答案: {final_answer}")
                    return final_answer
                else:
                    observation = "错误: Finish 格式不正确。"
                    observation_str = f"Observation: {observation}"
                    print(observation_str)
                    print("=" * 50)
                    self.prompt_history.append(observation_str)
                    continue

            tool_name, kwargs = self._parse_tool_call(action_str)
            if not tool_name:
                observation = "错误: 无法解析工具调用格式。"
            elif tool_name not in AVAILABLE_TOOLS:
                observation = f"错误: 未定义的工具 '{tool_name}'"
            else:
                try:
                    observation = AVAILABLE_TOOLS[tool_name](**kwargs)
                except TypeError as e:
                    observation = f"错误: 工具参数不匹配 - {e}"
                except Exception as e:
                    observation = f"错误: 工具执行失败 - {e}"

            observation_str = f"Observation: {observation}"
            print(observation_str)
            print("=" * 50)

            self.prompt_history.append(observation_str)

        return "错误: 超过最大循环次数，任务未完成。"


# =========================
# 5. 程序入口
# =========================
def main():
    # 这里替换成你自己的配置
    API_KEY = os.environ.get("OPENAI_API_KEY", "sk-VJmPmmSBd1fPjmXV82C664E20b3f4bEb8330Bc14Fb641a01")
    BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://aihubmix.com/v1")
    MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "kimi-for-coding-free")

    llm = OpenAICompatibleClient(
        model=MODEL_ID,
        api_key=API_KEY,
        base_url=BASE_URL,
    )

    agent = TravelAgent(llm=llm, max_steps=5)

    user_prompt = "你好，请帮我查询一下今天北京的天气a，然后根据天气推荐一个合适的旅游景点。"
    result = agent.run(user_prompt)

    print("\n最终返回结果：")
    print(result)


if __name__ == "__main__":
    main()