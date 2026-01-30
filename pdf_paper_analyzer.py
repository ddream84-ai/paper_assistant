#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PDF论文解读工具
功能：读取PDF论文文件，提取文本内容，并使用太极模型服务进行智能解读
"""

import os
import json
import uuid
import requests
import PyPDF2
from typing import Optional, Dict, List


class PDFPaperAnalyzer:
    """PDF论文分析器"""
    
    def __init__(self, api_url: str = None, api_key: str = None, model: str = "model_testing"):
        """
        初始化PDF论文分析器
        
        参数:
        - api_url: 太极模型服务地址
        - api_key: API密钥
        - model: 使用的模型名称
        """
        self.api_url = api_url or "http://taiji-stream-server-online-openapi.turbotke.production.polaris:1081/openapi/chat/completions"
        self.api_key = api_key or "Bearer 7auGXNATFSKl7dF"
        self.model = model
        
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        从PDF文件中提取文本内容
        
        参数:
        - pdf_path: PDF文件路径
        
        返回:
        - 提取的文本内容
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")
        
        text_content = []
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                total_pages = len(pdf_reader.pages)
                
                print(f"正在读取PDF文件: {pdf_path}")
                print(f"总页数: {total_pages}")
                
                for page_num in range(total_pages):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    if text.strip():
                        text_content.append(f"--- 第 {page_num + 1} 页 ---\n{text}\n")
                
                full_text = "\n".join(text_content)
                print(f"成功提取文本，总字符数: {len(full_text)}")
                return full_text
                
        except Exception as e:
            raise Exception(f"PDF文本提取失败: {str(e)}")
    
    def call_llm(self, messages: List[Dict], temperature: float = 0.7, 
                 max_tokens: int = 4096, stream: bool = False) -> Dict:
        """
        调用太极模型服务
        
        参数:
        - messages: 消息列表，格式为 [{"role": "system/user/assistant", "content": "..."}]
        - temperature: 温度参数，控制随机性 (0-2)
        - max_tokens: 最大输出token数
        - stream: 是否使用流式输出
        
        返回:
        - 模型响应结果
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": self.api_key,
        }
        
        json_data = {
            "query_id": "pdf_analysis_" + str(uuid.uuid4()),
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": 0.9,
            "max_tokens": max_tokens,
            "stream": stream
        }
        
        try:
            print(f"\n正在调用大模型服务...")
            resp = requests.post(self.api_url, headers=headers, json=json_data, 
                               stream=stream, timeout=180)
            resp.raise_for_status()
            
            if stream:
                return resp
            else:
                result = resp.json()
                return result
                
        except requests.exceptions.RequestException as e:
            raise Exception(f"模型调用失败: {str(e)}")
    
    def analyze_paper(self, pdf_path: str, analysis_type: str = "summary", 
                     custom_prompt: Optional[str] = None) -> str:
        """
        分析论文内容
        
        参数:
        - pdf_path: PDF文件路径
        - analysis_type: 分析类型，可选值:
            - "summary": 论文摘要
            - "detailed": 详细解读
            - "key_points": 关键要点提取
            - "methodology": 方法论分析
            - "custom": 自定义分析（需提供custom_prompt）
        - custom_prompt: 自定义提示词（当analysis_type为"custom"时使用）
        
        返回:
        - 分析结果文本
        """
        # 1. 提取PDF文本
        paper_text = self.extract_text_from_pdf(pdf_path)

        #print(f"paper_text:", paper_text[:2000])
        
        # 2. 根据文本长度决定是否需要截断
        max_input_length = 20000  # 限制输入长度，避免超过模型上下文窗口
        if len(paper_text) > max_input_length:
            print(f"警告: 论文文本过长({len(paper_text)}字符)，将截取前{max_input_length}字符")
            paper_text = paper_text[:max_input_length] + "\n...(内容已截断)"
        
        # 3. 构建提示词
        prompts = {
            "summary": """请仔细阅读以下论文内容，并提供一个全面的摘要，包括：
1. 研究背景和动机
2. 主要研究问题
3. 采用的方法
4. 核心发现和结论
5. 研究的创新点和贡献

论文内容：
{paper_text}""",
            
            "detailed": """请对以下论文进行详细解读，包括：
1. 论文的研究背景和相关工作
2. 研究方法的详细说明
3. 实验设计和数据分析
4. 主要结果和发现
5. 讨论和局限性
6. 未来研究方向

论文内容：
{paper_text}""",
            
            "key_points": """请从以下论文中提取关键要点，以清晰的列表形式呈现：
1. 核心观点（3-5个）
2. 重要数据和发现
3. 关键结论
4. 实际应用价值

论文内容：
{paper_text}""",
            
            "methodology": """请重点分析以下论文的研究方法，包括：
1. 研究设计类型
2. 数据收集方法
3. 分析技术和工具
4. 方法的优势和局限
5. 方法的可复现性

论文内容：
{paper_text}""",
            
            "custom": custom_prompt or "总结该论文解决的问题，主要创新工作，效果指标以及未来发展方向：\n{paper_text}"
        }
        
        #print(f"analysis_type:", analysis_type,f"\ncustom_prompt:", custom_prompt)
        prompt_template = prompts.get(analysis_type, prompts["summary"])
        user_prompt = prompt_template.format(paper_text=paper_text)
        
        print(f"user_prompt:", user_prompt[:2000])
        # 4. 构建消息
        messages = [
            {
                "role": "system", 
                "content": "你是一位专业的学术论文分析专家，擅长阅读和解读各类学术论文。你的分析准确、深入、条理清晰。"
            },
            {
                "role": "user", 
                "content": user_prompt
            }
        ]
        
        # 5. 调用大模型
        response = self.call_llm(messages, temperature=0.7, max_tokens=10240)
        
        #print(f"模型响应: {response}")
        # 6. 提取结果
        if 'choices' in response and len(response['choices']) > 0:
            analysis_result = response['choices'][0]['message']['content']
            reasoning_content = response['choices'][0]['message']['reasoning_content']
            return analysis_result + "\n\n" + reasoning_content
        else:
            raise Exception(f"模型返回格式异常: {response}")
    
    def batch_analyze(self, pdf_path: str, output_file: Optional[str] = None) -> Dict[str, str]:
        """
        对论文进行多维度批量分析
        
        参数:
        - pdf_path: PDF文件路径
        - output_file: 输出文件路径（可选，如果提供则保存结果到文件）
        
        返回:
        - 包含多种分析结果的字典
        """
        results = {}
        analysis_types = ["summary", "key_points", "methodology"]
        
        for analysis_type in analysis_types:
            print(f"\n{'='*60}")
            print(f"正在进行 {analysis_type} 分析...")
            print(f"{'='*60}")
            
            try:
                result = self.analyze_paper(pdf_path, analysis_type)
                results[analysis_type] = result
                print(f"\n{analysis_type} 分析完成！")
            except Exception as e:
                results[analysis_type] = f"分析失败: {str(e)}"
                print(f"\n{analysis_type} 分析失败: {str(e)}")
        
        # 保存结果到文件
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("PDF论文分析报告\n")
                f.write("=" * 80 + "\n\n")
                f.write(f"论文文件: {pdf_path}\n\n")
                
                for analysis_type, result in results.items():
                    f.write("\n" + "=" * 80 + "\n")
                    f.write(f"{analysis_type.upper()} 分析结果\n")
                    f.write("=" * 80 + "\n\n")
                    f.write(result)
                    f.write("\n\n")
            
            print(f"\n分析结果已保存到: {output_file}")
        
        return results


def main():
    """主函数 - 使用示例"""
    
    # 初始化分析器
    analyzer = PDFPaperAnalyzer(
        model="model_testing"  # 可以根据需要修改模型名称
    )
    
    # 示例1: 单个分析
    pdf_file = "../data/2501.13007.pdf"  # 替换为实际的PDF文件路径
    
    if os.path.exists(pdf_file):
        print("示例1: 生成论文摘要")
        try:
            summary = analyzer.analyze_paper(pdf_file, analysis_type="custom")
            print("\n" + "="*60)

            print("论文摘要:")
            print("="*60)
            print(summary)
        except Exception as e:
            print(f"分析失败: {str(e)}")
    else:
        print(f"请将PDF文件放置在: {pdf_file}")
        print("\n或者修改代码中的 pdf_file 变量为实际的PDF文件路径")
    
    # 示例2: 批量分析（取消注释以使用）
    # if os.path.exists(pdf_file):
    #     print("\n\n示例2: 批量多维度分析")
    #     output_file = "paper_analysis_report.txt"
    #     results = analyzer.batch_analyze(pdf_file, output_file)
    
    # 示例3: 自定义分析（取消注释以使用）
    # if os.path.exists(pdf_file):
    #     print("\n\n示例3: 自定义分析")
    #     custom_prompt = """请分析这篇论文的创新点，并评估其在实际应用中的价值。
    #     论文内容：
    #     {paper_text}"""
    #     
    #     result = analyzer.analyze_paper(pdf_file, analysis_type="custom", 
    #                                     custom_prompt=custom_prompt)
    #     print(result)


if __name__ == "__main__":
    main()
