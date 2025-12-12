"""
招标文档字段抽取工具（异步版）
使用 LangChain + 本地大模型进行字段抽取
"""

import os
import json
import asyncio
from pathlib import Path
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


# 需要抽取的字段列表
REQUIRED_FIELDS = ["招标人", "招标人联系方式", "招标代理机构", "招标代理机构联系方式", "投资金额", "建设地点"]

# 超时时间（秒）
TIMEOUT_SECONDS = 60

# 提示词池配置文件路径
PROMPTS_FILE = Path(__file__).parent / "prompts.json"


def load_field_aliases() -> dict:
    """加载字段别名池"""
    if PROMPTS_FILE.exists():
        with open(PROMPTS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def build_prompt_from_aliases(aliases: dict) -> str:
    """根据别名池动态生成提示词"""
    field_desc = []
    for field, names in aliases.items():
        if len(names) > 1:
            field_desc.append(f"- {field}：也可能叫 {'/'.join(names[1:])}")
        else:
            field_desc.append(f"- {field}")
    
    return f"""从以下招标文档中提取信息，直接输出JSON：

字段说明：
{chr(10).join(field_desc)}

文档：
{{document}}

JSON："""


# 加载别名池并生成提示词
FIELD_ALIASES = load_field_aliases()
EXTRACTION_PROMPT = build_prompt_from_aliases(FIELD_ALIASES) if FIELD_ALIASES else """从以下招标文档中提取信息，直接输出JSON：

字段说明：
- 招标人：也叫"项目业主"
- 招标人联系方式：也叫"招标人联系电话"
- 招标代理机构
- 招标代理机构联系方式：也叫"招标代理机构联系电话"  
- 投资金额：投资总额/投标最高限价
- 建设地点

文档：
{document}

JSON："""


class BiddingExtractor:
    """招标文档字段抽取器（异步）"""
    
    def __init__(self, model_name: str = "qwen2.5:1.5b", base_url: str = "http://localhost:11434", timeout: int = TIMEOUT_SECONDS):
        self.llm = ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0,
            format="json",
        )
        self.prompt = ChatPromptTemplate.from_template(EXTRACTION_PROMPT)
        self.timeout = timeout
    
    async def extract(self, document: str) -> dict:
        """异步抽取字段"""
        # 只取前 3000 字符
        doc_truncated = document[:3000] if len(document) > 3000 else document
        
        try:
            chain = self.prompt | self.llm
            response = await asyncio.wait_for(
                chain.ainvoke({"document": doc_truncated}),
                timeout=self.timeout
            )
            result = json.loads(response.content)
            
            for field in REQUIRED_FIELDS:
                if field not in result:
                    result[field] = None
            return result
            
        except asyncio.TimeoutError:
            print(f"  ⚠️ 处理超时（>{self.timeout}秒），跳过")
            return {field: None for field in REQUIRED_FIELDS}
        except Exception as e:
            print(f"  抽取出错: {e}")
            return {field: None for field in REQUIRED_FIELDS}
    
    async def extract_from_file(self, file_path: str) -> dict:
        """从文件中异步抽取字段"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        result = await self.extract(content)
        result['source_file'] = os.path.basename(file_path)
        return result


def validate_result(result: dict) -> dict:
    """验证和清洗抽取结果"""
    cleaned = {}
    
    for key, value in result.items():
        if key == 'source_file' or key == 'error':
            cleaned[key] = value
            continue
            
        if value is None or value == "" or value == "无" or value == "/":
            cleaned[key] = None
        else:
            if isinstance(value, str):
                value = value.strip()
                value = ' '.join(value.split())
            cleaned[key] = value
    
    return cleaned


async def process_file(extractor: BiddingExtractor, file_path: Path) -> dict:
    """处理单个文件"""
    print(f"开始处理: {file_path.name}")
    result = await extractor.extract_from_file(str(file_path))
    result = validate_result(result)
    print(f"完成: {file_path.name}")
    return result


async def process_directory(docs_dir: str, output_file: str = "results.json", 
                           model_name: str = "qwen2.5:1.5b"):
    """异步处理目录下的所有文档"""
    extractor = BiddingExtractor(model_name=model_name)
    
    docs_path = Path(docs_dir)
    files = list(docs_path.glob("*.txt"))
    
    print(f"找到 {len(files)} 个文档文件")
    print(f"使用模型: {model_name}")
    print("-" * 50)
    
    # 并发处理所有文件
    tasks = [process_file(extractor, f) for f in files]
    results = await asyncio.gather(*tasks)
    
    # 打印结果
    print("\n" + "=" * 50)
    for result in results:
        print(f"\n文件: {result.get('source_file')}")
        print(f"  招标人: {result.get('招标人')}")
        print(f"  招标人联系方式: {result.get('招标人联系方式')}")
        print(f"  招标代理机构: {result.get('招标代理机构')}")
        print(f"  招标代理机构联系方式: {result.get('招标代理机构联系方式')}")
        print(f"  投资金额: {result.get('投资金额')}")
        print(f"  建设地点: {result.get('建设地点')}")
    
    # 保存结果
    output_path = Path(docs_dir).parent / "extract" / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n处理完成！结果已保存到: {output_path}")
    return results


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="招标文档字段抽取工具（异步版）")
    parser.add_argument("--docs-dir", "-d", type=str, default="../docs",
                       help="文档目录路径")
    parser.add_argument("--output", "-o", type=str, default="results.json",
                       help="输出结果文件名")
    parser.add_argument("--model", "-m", type=str, default="qwen2.5:1.5b",
                       help="Ollama 模型名称 (默认: qwen2.5:1.5b)")
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    docs_dir = (script_dir / args.docs_dir).resolve()
    
    if not docs_dir.exists():
        print(f"错误: 文档目录不存在: {docs_dir}")
        return
    
    asyncio.run(process_directory(str(docs_dir), args.output, args.model))


if __name__ == "__main__":
    main()
