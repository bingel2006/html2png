#!/usr/bin/env python3
"""
增强版 Markdown to HTML/PNG 转换工具
支持AI模型处理、自定义模板编辑、分页输出
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
import markdown
from flask import Flask, render_template_string, request, jsonify, send_file
from flask_cors import CORS
from jinja2 import Template
import re
import requests
import traceback
from playwright.sync_api import sync_playwright  # 添加 Playwright 导入

app = Flask(__name__)
CORS(app)

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

TEMPLATES_DIR = Path("templates")
TEMPLATES_DIR.mkdir(exist_ok=True)

CONFIG_FILE = Path("config.json")

# 默认配置
DEFAULT_CONFIG = {
    "models": {
        "ollama": {
            "enabled": True,
            "url": "http://localhost:11434",
            "models": ["llama2", "mistral", "qwen"]
        },
        "openai": {
            "enabled": False,
            "api_key": "",
            "model": "gpt-3.5-turbo",
            "base_url": "https://api.openai.com/v1"
        },
        "anthropic": {
            "enabled": False,
            "api_key": "",
            "model": "claude-3-sonnet-20240229"
        }
    },
    "template": {
        "max_chars_per_page": 3000,
        "page_width": 1200,
        "page_height": 1600,
        "font_size": "16px",
        "line_height": 1.6,
        "current_template": "default"
    }
}

# 默认HTML模板
DEFAULT_TEMPLATE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ title }}</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
            line-height: {{ line_height }};
            color: #333;
            background: #f5f5f5;
            font-size: {{ font_size }};
        }
        
        .container {
            max-width: {{ page_width }}px;
            margin: 40px auto;
            background: white;
            padding: 60px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            border-radius: 8px;
        }
        
        .page-info {
            text-align: center;
            color: #999;
            font-size: 0.85em;
            margin-bottom: 20px;
        }
        
        h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            color: #1a1a1a;
            text-align: center;
        }
        
        .subtitle {
            text-align: center;
            color: #999;
            margin-bottom: 40px;
            font-size: 0.95em;
        }
        
        h2 {
            font-size: 1.8em;
            margin-top: 30px;
            margin-bottom: 15px;
            color: #2c3e50;
            border-left: 4px solid #3498db;
            padding-left: 12px;
        }
        
        h3 {
            font-size: 1.3em;
            margin-top: 20px;
            margin-bottom: 10px;
            color: #34495e;
        }
        
        p, li {
            margin-bottom: 12px;
        }
        
        ul, ol {
            margin-left: 24px;
            margin-bottom: 15px;
        }
        
        code {
            background: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: "Monaco", monospace;
            font-size: 0.9em;
        }
        
        pre {
            background: #2c3e50;
            color: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
            margin: 15px 0;
        }
        
        pre code {
            background: none;
            color: inherit;
            padding: 0;
        }
        
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }
        
        th, td {
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }
        
        th {
            background: #ecf0f1;
            font-weight: bold;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>{{ title }}</h1>
        {% if subtitle %}<div class="subtitle">{{ subtitle }}</div>{% endif %}
        {% if page_info %}<div class="page-info">{{ page_info }}</div>{% endif %}
        <div class="content">
            {{ content|safe }}
        </div>
    </div>
</body>
</html>"""

# 模板规则说明
TEMPLATE_RULES = """
# 模板编写规则

## 必须包含的Jinja2变量：
- {{ title }} - 文档标题
- {{ content|safe }} - Markdown转换后的HTML内容

## 可选的Jinja2变量：
- {{ subtitle }} - 副标题
- {{ page_info }} - 页码信息（多页时自动填充）
- {{ page_width }} - 页面宽度（像素）
- {{ font_size }} - 字体大小
- {{ line_height }} - 行高

## 示例用法：
{% if subtitle %}
<div class="subtitle">{{ subtitle }}</div>
{% endif %}

## 注意事项：
1. 必须是完整的HTML文档（包含<!DOCTYPE html>）
2. 使用{{ content|safe }}输出内容（不要转义HTML）
3. 建议使用内联CSS样式（避免外部依赖）
4. 支持响应式设计和打印样式
"""

def load_config():
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding='utf-8'))
        except:
            return DEFAULT_CONFIG
    else:
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG

def save_config(config):
    CONFIG_FILE.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')

config = load_config()

# 初始化默认模板
default_template_path = TEMPLATES_DIR / "default.html"
if not default_template_path.exists():
    default_template_path.write_text(DEFAULT_TEMPLATE_HTML, encoding='utf-8')

class AIProcessor:
    """AI模型处理器"""
    
    @staticmethod
    def call_ollama(model: str, prompt: str) -> str:
        """调用Ollama本地模型"""
        try:
            url = f"{config['models']['ollama']['url']}/api/generate"
            response = requests.post(url, json={
                "model": model,
                "prompt": prompt,
                "stream": False
            }, timeout=60)
            
            if response.status_code == 200:
                return response.json().get('response', '')
            return ""
        except Exception as e:
            print(f"Ollama error: {e}")
            return ""
    
    @staticmethod
    def call_openai(prompt: str) -> str:
        """调用OpenAI API"""
        try:
            cfg = config['models']['openai']
            headers = {
                "Authorization": f"Bearer {cfg['api_key']}",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                f"{cfg['base_url']}/chat/completions",
                headers=headers,
                json={
                    "model": cfg['model'],
                    "messages": [{"role": "user", "content": prompt}]
                },
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()['choices'][0]['message']['content']
            return ""
        except Exception as e:
            print(f"OpenAI error: {e}")
            return ""
    
    @staticmethod
    def call_anthropic(prompt: str) -> str:
        """调用Anthropic Claude API"""
        try:
            cfg = config['models']['anthropic']
            headers = {
                "x-api-key": cfg['api_key'],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json"
            }
            
            response = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json={
                    "model": cfg['model'],
                    "max_tokens": 4096,
                    "messages": [{"role": "user", "content": prompt}]
                },
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()['content'][0]['text']
            return ""
        except Exception as e:
            print(f"Anthropic error: {e}")
            return ""
    
    @staticmethod
    def auto_extract_title(text: str, model_type: str, model_name: str = None) -> Dict[str, str]:
        """自动提取标题和副标题"""
        prompt = f"""分析以下文本,提取合适的标题和副标题。

文本:
{text[:1000]}

请以JSON格式返回:
{{"title": "主标题", "subtitle": "副标题"}}

只返回JSON,不要其他内容。"""

        result = {"title": "未命名文档", "subtitle": ""}
        
        try:
            if model_type == "ollama":
                response = AIProcessor.call_ollama(model_name, prompt)
            elif model_type == "openai":
                response = AIProcessor.call_openai(prompt)
            elif model_type == "anthropic":
                response = AIProcessor.call_anthropic(prompt)
            else:
                return result
            
            import re
            json_match = re.search(r'\{[^{}]*"title"[^{}]*\}', response)
            if json_match:
                parsed = json.loads(json_match.group())
                result.update(parsed)
        except Exception as e:
            print(f"Auto extract error: {e}")
        
        return result

class MarkdownConverter:
    def __init__(self, template_content: str = None):
        if template_content:
            self.template = Template(template_content)
        else:
            self.template = Template(DEFAULT_TEMPLATE_HTML)
    
    def split_content(self, md_content: str, max_chars: int) -> List[str]:
        """按字符数分割内容"""
        if len(md_content) <= max_chars:
            return [md_content]
        
        paragraphs = md_content.split('\n\n')
        pages = []
        current_page = []
        current_length = 0
        
        for para in paragraphs:
            para_len = len(para)
            
            if current_length + para_len > max_chars and current_page:
                pages.append('\n\n'.join(current_page))
                current_page = [para]
                current_length = para_len
            else:
                current_page.append(para)
                current_length += para_len
        
        if current_page:
            pages.append('\n\n'.join(current_page))
        
        return pages
    
    def md_to_html(self, md_content: str, title: str = "Document", 
                   subtitle: str = "", page_num: int = None, total_pages: int = None) -> str:
        """转换Markdown为HTML"""
        html_content = markdown.markdown(md_content, extensions=[
            'markdown.extensions.tables',
            'markdown.extensions.fenced_code',
            'markdown.extensions.codehilite',
            'markdown.extensions.toc',
            'markdown.extensions.nl2br',
        ])
        
        page_info = ""
        if page_num and total_pages:
            page_info = f"第 {page_num} 页 / 共 {total_pages} 页"
        
        rendered_html = self.template.render(
            title=title,
            subtitle=subtitle,
            content=html_content,
            page_info=page_info,
            page_width=config['template']['page_width'],
            font_size=config['template']['font_size'],
            line_height=config['template']['line_height']
        )
        
        return rendered_html

converter = MarkdownConverter()

@app.route('/')
def index():
    """主页UI"""
    template_files = [f.stem for f in TEMPLATES_DIR.glob("*.html")]
    template_options = ''.join([f'<option value="{t}">{t}</option>' for t in template_files])
    
    return f'''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI增强 Markdown 转换工具</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        .header {{
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }}
        .header h1 {{ font-size: 2.5em; margin-bottom: 10px; }}
        .header p {{ font-size: 1.1em; opacity: 0.9; }}
        .tabs {{
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
        }}
        .tab {{
            padding: 12px 24px;
            background: rgba(255,255,255,0.2);
            color: white;
            border: none;
            border-radius: 8px 8px 0 0;
            cursor: pointer;
            font-size: 1em;
            transition: all 0.3s;
        }}
        .tab.active {{
            background: white;
            color: #667eea;
        }}
        .panel {{
            background: white;
            border-radius: 0 12px 12px 12px;
            padding: 30px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            margin-bottom: 20px;
        }}
        .tab-content {{ display: none; }}
        .tab-content.active {{ display: block; }}
        .form-group {{ margin-bottom: 20px; }}
        label {{
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #333;
        }}
        input[type="text"],
        input[type="number"],
        textarea,
        select {{
            width: 100%;
            padding: 12px;
            border: 1px solid #ddd;
            border-radius: 6px;
            font-family: inherit;
            font-size: 1em;
        }}
        textarea {{ 
            min-height: 300px; 
            resize: vertical;
            font-family: "Monaco", "Menlo", monospace;
        }}
        .checkbox-group {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .checkbox-group input[type="checkbox"] {{
            width: auto;
        }}
        .grid-2 {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }}
        .grid-3 {{
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 15px;
        }}
        .button-group {{
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }}
        button {{
            padding: 12px 24px;
            border: none;
            border-radius: 6px;
            font-size: 1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
        }}
        .btn-primary {{
            background: #667eea;
            color: white;
            flex: 1;
            min-width: 120px;
        }}
        .btn-primary:hover {{ background: #5568d3; }}
        .btn-secondary {{
            background: #f0f0f0;
            color: #333;
        }}
        .btn-secondary:hover {{ background: #e0e0e0; }}
        .btn-danger {{
            background: #e74c3c;
            color: white;
        }}
        .btn-danger:hover {{ background: #c0392b; }}
        .btn-success {{
            background: #27ae60;
            color: white;
        }}
        .btn-success:hover {{ background: #229954; }}
        .message {{
            padding: 12px;
            border-radius: 6px;
            margin-bottom: 15px;
            display: none;
        }}
        .message.success {{
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }}
        .message.error {{
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }}
        #preview {{
            background: #f9f9f9;
            border: 1px solid #ddd;
            border-radius: 6px;
            padding: 20px;
            max-height: 500px;
            overflow-y: auto;
        }}
        .loading {{
            display: none;
            text-align: center;
            padding: 20px;
        }}
        .spinner {{
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 10px;
        }}
        @keyframes spin {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
        .template-list {{
            max-height: 200px;
            overflow-y: auto;
            border: 1px solid #ddd;
            border-radius: 6px;
            padding: 10px;
        }}
        .template-item {{
            padding: 10px;
            margin-bottom: 8px;
            background: #f8f9fa;
            border-radius: 4px;
            cursor: pointer;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .template-item:hover {{
            background: #e9ecef;
        }}
        .template-item.active {{
            background: #667eea;
            color: white;
        }}
        .code-editor {{
            min-height: 400px;
            font-family: "Monaco", "Menlo", monospace;
            font-size: 13px;
        }}
        .rules-box {{
            background: #fff3cd;
            border: 1px solid #ffc107;
            padding: 15px;
            border-radius: 6px;
            margin-bottom: 20px;
            font-size: 0.9em;
        }}
        .rules-box h4 {{
            margin-bottom: 10px;
            color: #856404;
        }}
        .rules-box ul {{
            margin-left: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 AI增强 Markdown 转换工具</h1>
            <p>支持AI模型处理、自定义模板、智能分页</p>
        </div>
        
        <div class="tabs">
            <button class="tab active" onclick="switchTab('convert')">📝 转换</button>
            <button class="tab" onclick="switchTab('templates')">🎨 模板管理</button>
            <button class="tab" onclick="switchTab('config')">⚙️ 配置</button>
        </div>
        
        <div class="panel">
            <div id="message" class="message"></div>
            
            <!-- 转换标签页 -->
            <div id="convert-tab" class="tab-content active">
                <div class="form-group">
                    <label>🎨 选择模板</label>
                    <div class="grid-3">
                        <select id="templateSelect">
                            {template_options}
                        </select>
                        <button class="btn-secondary" onclick="previewTemplate()">👁️ 预览模板</button>
                    </div>
                </div>
                
                <div class="form-group">
                    <label>🤖 AI处理选项</label>
                    <div class="grid-2">
                        <select id="aiModel">
                            <option value="">不使用AI</option>
                            <option value="ollama:llama2">Ollama - llama2</option>
                            <option value="ollama:mistral">Ollama - mistral</option>
                            <option value="ollama:qwen">Ollama - qwen</option>
                            <option value="openai">OpenAI GPT</option>
                            <option value="anthropic">Claude</option>
                        </select>
                        <button class="btn-secondary" onclick="autoExtractTitle()">🎯 自动提取标题</button>
                    </div>
                </div>
                
                <div class="form-group">
                    <label for="title">文档标题</label>
                    <input type="text" id="title" placeholder="输入标题或让AI自动提取" value="AI 自动化图谱">
                </div>
                
                <div class="form-group">
                    <label for="subtitle">副标题</label>
                    <input type="text" id="subtitle" placeholder="输入副标题(可选)" value="">
                </div>
                
                <div class="form-group">
                    <label for="markdown">Markdown 内容</label>
                    <textarea id="markdown" placeholder="输入 Markdown 格式的内容...">## 核心框架:连续增系

工作流 → AI 工作流 → 智能体工作流 → 智能体

## 工作流(Workflow)

纯确定性自动化。基于固定规则,无AI介入。

示例:新潜在客户触发→直接发送SMS→添加到CRM

优点:高效可预测、独立灵活</textarea>
                </div>
                
                <div class="form-group">
                    <label class="checkbox-group">
                        <input type="checkbox" id="enablePaging" checked>
                        启用自动分页 (长文本自动分割为多页)
                    </label>
                </div>
                
                <div class="button-group">
                    <button class="btn-primary" onclick="convertToHtml()">📄 转换为 HTML</button>
                    <button class="btn-primary" onclick="exportToPng()">📸 导出为 PNG</button>
                    <button class="btn-secondary" onclick="downloadAll()">⬇️ 下载全部</button>
                </div>
            </div>
            
            <!-- 模板管理标签页 -->
            <div id="templates-tab" class="tab-content">
                <div class="rules-box">
                    <h4>📋 模板编写规则</h4>
                    <ul>
                        <li><strong>必须变量:</strong> {{{{ title }}}}, {{{{ content|safe }}}}</li>
                        <li><strong>可选变量:</strong> {{{{ subtitle }}}}, {{{{ page_info }}}}, {{{{ page_width }}}}, {{{{ font_size }}}}, {{{{ line_height }}}}</li>
                        <li>必须是完整的HTML文档(包含&lt;!DOCTYPE html&gt;)</li>
                        <li>使用 {{{{ content|safe }}}} 输出内容(不要转义)</li>
                        <li>建议使用内联CSS,避免外部依赖</li>
                    </ul>
                </div>
                
                <div class="grid-2">
                    <div>
                        <h3>模板列表</h3>
                        <div class="template-list" id="templateList"></div>
                        <div style="margin-top: 10px;">
                            <input type="text" id="newTemplateName" placeholder="新模板名称">
                            <button class="btn-success" onclick="createNewTemplate()">➕ 新建模板</button>
                        </div>
                    </div>
                    <div>
                        <h3>快速操作</h3>
                        <button class="btn-secondary" onclick="loadTemplateForEdit()" style="width: 100%; margin-bottom: 10px;">📝 编辑选中模板</button>
                        <button class="btn-secondary" onclick="duplicateTemplate()" style="width: 100%; margin-bottom: 10px;">📋 复制模板</button>
                        <button class="btn-danger" onclick="deleteTemplate()" style="width: 100%;">🗑️ 删除模板</button>
                    </div>
                </div>
                
                <div class="form-group" style="margin-top: 20px;">
                    <label for="templateEditor">模板代码编辑器</label>
                    <textarea id="templateEditor" class="code-editor" placeholder="在此编辑HTML模板代码..."></textarea>
                </div>
                
                <div class="button-group">
                    <button class="btn-success" onclick="saveTemplate()">💾 保存模板</button>
                    <button class="btn-secondary" onclick="validateTemplate()">✓ 验证模板</button>
                    <button class="btn-secondary" onclick="showTemplateRules()">📖 查看完整规则</button>
                </div>
            </div>
            
            <!-- 配置标签页 -->
            <div id="config-tab" class="tab-content">
                <h3>模板配置</h3>
                <div class="grid-2">
                    <div class="form-group">
                        <label for="pageWidth">页面宽度 (px)</label>
                        <input type="number" id="pageWidth" value="1200">
                    </div>
                    <div class="form-group">
                        <label for="pageHeight">页面高度 (px)</label>
                        <input type="number" id="pageHeight" value="1600">
                    </div>
                    <div class="form-group">
                        <label for="maxChars">每页最大字符数</label>
                        <input type="number" id="maxChars" value="3000">
                    </div>
                    <div class="form-group">
                        <label for="fontSize">字体大小</label>
                        <input type="text" id="fontSize" value="16px">
                    </div>
                </div>
                
                <h3 style="margin-top: 30px;">AI模型配置</h3>
                <div class="form-group">
                    <label for="ollamaUrl">Ollama URL</label>
                    <input type="text" id="ollamaUrl" value="http://localhost:11434">
                </div>
                <div class="form-group">
                    <label for="openaiKey">OpenAI API Key</label>
                    <input type="text" id="openaiKey" placeholder="sk-...">
                </div>
                <div class="form-group">
                    <label for="anthropicKey">Anthropic API Key</label>
                    <input type="text" id="anthropicKey" placeholder="sk-ant-...">
                </div>
                
                <button class="btn-primary" onclick="saveConfig()">💾 保存配置</button>
                <button class="btn-secondary" onclick="loadConfig()">🔄 重新加载</button>
            </div>
        </div>
        
        <div class="panel">
            <h2>预览</h2>
            <div id="preview">点击"转换为HTML"查看预览...</div>
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p id="loadingText">处理中...</p>
            </div>
        </div>
    </div>
    
    <script>
        let convertedPages = [];
        let currentEditingTemplate = 'default';
        
        function switchTab(tab) {{
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            
            event.target.classList.add('active');
            document.getElementById(tab + '-tab').classList.add('active');
            
            if (tab === 'templates') {{
                loadTemplateList();
            }}
        }}
        
        // ===== 模板管理功能 =====
        async function loadTemplateList() {{
            try {{
                const response = await fetch('/api/templates/list');
                const data = await response.json();
                
                const list = document.getElementById('templateList');
                list.innerHTML = '';
                
                data.templates.forEach(name => {{
                    const item = document.createElement('div');
                    item.className = 'template-item' + (name === currentEditingTemplate ? ' active' : '');
                    item.innerHTML = `<span>${{name}}</span>`;
                    item.onclick = () => selectTemplate(name);
                    list.appendChild(item);
                }});
            }} catch (error) {{
                showMessage('加载模板列表失败: ' + error.message, 'error');
            }}
        }}
        
        function selectTemplate(name) {{
            currentEditingTemplate = name;
            document.querySelectorAll('.template-item').forEach(item => {{
                item.classList.remove('active');
                if (item.textContent.trim() === name) {{
                    item.classList.add('active');
                }}
            }});
        }}
        
        async function loadTemplateForEdit() {{
            try {{
                const response = await fetch(`/api/templates/get/${{currentEditingTemplate}}`);
                const data = await response.json();
                
                if (data.success) {{
                    document.getElementById('templateEditor').value = data.content;
                    showMessage(`模板 "${{currentEditingTemplate}}" 已加载`, 'success');
                }} else {{
                    showMessage('加载失败: ' + data.error, 'error');
                }}
            }} catch (error) {{
                showMessage('加载失败: ' + error.message, 'error');
            }}
        }}
        
        async function createNewTemplate() {{
            const name = document.getElementById('newTemplateName').value.trim();
            if (!name) {{
                showMessage('请输入模板名称', 'error');
                return;
            }}
            
            try {{
                const response = await fetch('/api/templates/create', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ name: name }})
                }});
                
                const data = await response.json();
                if (data.success) {{
                    showMessage('模板创建成功', 'success');
                    document.getElementById('newTemplateName').value = '';
                    currentEditingTemplate = name;
                    await loadTemplateList();
                    await loadTemplateForEdit();
                }} else {{
                    showMessage('创建失败: ' + data.error, 'error');
                }}
            }} catch (error) {{
                showMessage('创建失败: ' + error.message, 'error');
            }}
        }}
        
        async function saveTemplate() {{
            const content = document.getElementById('templateEditor').value;
            
            if (!content.trim()) {{
                showMessage('模板内容不能为空', 'error');
                return;
            }}
            
            try {{
                const response = await fetch('/api/templates/save', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{
                        name: currentEditingTemplate,
                        content: content
                    }})
                }});
                
                const data = await response.json();
                if (data.success) {{
                    showMessage('模板保存成功', 'success');
                    // 更新转换页面的模板选择
                    updateTemplateSelect();
                }} else {{
                    showMessage('保存失败: ' + data.error, 'error');
                }}
            }} catch (error) {{
                showMessage('保存失败: ' + error.message, 'error');
            }}
        }}
        
        async function validateTemplate() {{
            const content = document.getElementById('templateEditor').value;
            
            try {{
                const response = await fetch('/api/templates/validate', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ content: content }})
                }});
                
                const data = await response.json();
                if (data.valid) {{
                    showMessage('✓ 模板验证通过!', 'success');
                }} else {{
                    showMessage('验证失败: ' + data.errors.join(', '), 'error');
                }}
            }} catch (error) {{
                showMessage('验证失败: ' + error.message, 'error');
            }}
        }}
        
        async function duplicateTemplate() {{
            const newName = prompt(`复制模板 "${{currentEditingTemplate}}" 为:`, `${{currentEditingTemplate}}_copy`);
            if (!newName) return;
            
            try {{
                const response = await fetch('/api/templates/duplicate', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{
                        source: currentEditingTemplate,
                        target: newName
                    }})
                }});
                
                const data = await response.json();
                if (data.success) {{
                    showMessage('模板复制成功', 'success');
                    currentEditingTemplate = newName;
                    await loadTemplateList();
                }} else {{
                    showMessage('复制失败: ' + data.error, 'error');
                }}
            }} catch (error) {{
                showMessage('复制失败: ' + error.message, 'error');
            }}
        }}
        
        async function deleteTemplate() {{
            if (currentEditingTemplate === 'default') {{
                showMessage('不能删除默认模板', 'error');
                return;
            }}
            
            if (!confirm(`确定要删除模板 "${{currentEditingTemplate}}" 吗?`)) {{
                return;
            }}
            
            try {{
                const response = await fetch(`/api/templates/delete/${{currentEditingTemplate}}`, {{
                    method: 'DELETE'
                }});
                
                const data = await response.json();
                if (data.success) {{
                    showMessage('模板删除成功', 'success');
                    currentEditingTemplate = 'default';
                    await loadTemplateList();
                    document.getElementById('templateEditor').value = '';
                }} else {{
                    showMessage('删除失败: ' + data.error, 'error');
                }}
            }} catch (error) {{
                showMessage('删除失败: ' + error.message, 'error');
            }}
        }}
        
        function showTemplateRules() {{
            alert(`模板编写规则:

必须包含的变量:
- {{{{ title }}}} - 文档标题
- {{{{ content|safe }}}} - 内容(必须用|safe)

可选变量:
- {{{{ subtitle }}}} - 副标题
- {{{{ page_info }}}} - 页码信息
- {{{{ page_width }}}} - 页面宽度
- {{{{ font_size }}}} - 字体大小
- {{{{ line_height }}}} - 行高

条件判断示例:
{{% if subtitle %}}
<div>{{{{ subtitle }}}}</div>
{{% endif %}}

注意事项:
1. 必须是完整HTML文档
2. 建议使用内联CSS
3. 使用 {{{{ content|safe }}}} 避免转义`);
        }}
        
        async function updateTemplateSelect() {{
            try {{
                const response = await fetch('/api/templates/list');
                const data = await response.json();
                
                const select = document.getElementById('templateSelect');
                const currentValue = select.value;
                
                select.innerHTML = '';
                data.templates.forEach(name => {{
                    const option = document.createElement('option');
                    option.value = name;
                    option.textContent = name;
                    select.appendChild(option);
                }});
                
                if (data.templates.includes(currentValue)) {{
                    select.value = currentValue;
                }}
            }} catch (error) {{
                console.error('更新模板选择失败:', error);
            }}
        }}
        
        async function previewTemplate() {{
            const templateName = document.getElementById('templateSelect').value;
            showMessage(`预览功能:将使用模板 "${{templateName}}" 进行转换`, 'success');
        }}
        
        // ===== 转换功能 =====
        async function autoExtractTitle() {{
            const markdown = document.getElementById('markdown').value;
            const aiModel = document.getElementById('aiModel').value;
            
            if (!aiModel) {{
                showMessage('请先选择AI模型', 'error');
                return;
            }}
            
            showLoading(true, '正在分析文本...');
            try {{
                const response = await fetch('/api/auto-title', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ markdown, ai_model: aiModel }})
                }});
                
                const data = await response.json();
                if (data.success) {{
                    document.getElementById('title').value = data.title;
                    document.getElementById('subtitle').value = data.subtitle || '';
                    showMessage('标题提取成功!', 'success');
                }} else {{
                    showMessage('提取失败: ' + data.error, 'error');
                }}
            }} catch (error) {{
                showMessage('错误: ' + error.message, 'error');
            }} finally {{
                showLoading(false);
            }}
        }}
        
        async function convertToHtml() {{
            const title = document.getElementById('title').value;
            const subtitle = document.getElementById('subtitle').value;
            const markdown = document.getElementById('markdown').value;
            const enablePaging = document.getElementById('enablePaging').checked;
            const templateName = document.getElementById('templateSelect').value;
            
            if (!title || !markdown) {{
                showMessage('请填写标题和内容', 'error');
                return;
            }}
            
            showLoading(true, '正在转换...');
            try {{
                const response = await fetch('/api/convert', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ 
                        title, 
                        subtitle, 
                        markdown,
                        enable_paging: enablePaging,
                        max_chars: parseInt(document.getElementById('maxChars').value),
                        template_name: templateName
                    }})
                }});
                
                const data = await response.json();
                if (data.success) {{
                    convertedPages = data.pages;
                    
                    let previewHtml = '';
                    if (data.pages.length > 1) {{
                        previewHtml = `<p><strong>✓ 已生成 ${{data.pages.length}} 页</strong></p><hr>`;
                        previewHtml += data.pages[0];
                    }} else {{
                        previewHtml = data.pages[0];
                    }}
                    
                    document.getElementById('preview').innerHTML = previewHtml;
                    showMessage(`转换成功! 共生成 ${{data.pages.length}} 页`, 'success');
                }} else {{
                    showMessage('转换失败: ' + data.error, 'error');
                }}
            }} catch (error) {{
                showMessage('错误: ' + error.message, 'error');
            }} finally {{
                showLoading(false);
            }}
        }}
        
        async function exportToPng() {{
            if (convertedPages.length === 0) {{
                showMessage('请先转换为 HTML', 'error');
                return;
            }}
            
            const title = document.getElementById('title').value;
            
            showLoading(true, '正在生成PNG，请稍候...');
            
            try {{
                const response = await fetch('/api/export-png', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ 
                        pages: convertedPages,
                        title: title
                    }})
                }});
                
                const data = await response.json();
                
                if (data.success) {{
                    // 自动下载所有PNG文件
                    for (let i = 0; i < data.files.length; i++) {{
                        const filename = data.files[i];
                        
                        const fileResponse = await fetch('/api/download/' + filename);
                        const blob = await fileResponse.blob();
                        
                        const url = window.URL.createObjectURL(blob);
                        const a = document.createElement('a');
                        a.href = url;
                        a.download = filename;
                        document.body.appendChild(a);
                        a.click();
                        document.body.removeChild(a);
                        window.URL.revokeObjectURL(url);
                        
                        if (i < data.files.length - 1) {{
                            await new Promise(r => setTimeout(r, 800));
                        }}
                    }}
                    
                    showMessage(`PNG 导出成功! 共 ${{data.count}} 个文件`, 'success');
                }} else {{
                    showMessage('导出失败: ' + data.error, 'error');
                }}
            }} catch (error) {{
                showMessage('错误: ' + error.message, 'error');
            }} finally {{
                showLoading(false);
            }}
        }}
        
        function downloadAll() {{
            if (convertedPages.length === 0) {{
                showMessage('请先转换为 HTML', 'error');
                return;
            }}
            
            const title = document.getElementById('title').value;
            convertedPages.forEach((page, i) => {{
                const blob = new Blob([page], {{ type: 'text/html' }});
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = convertedPages.length > 1 ? 
                    `${{title}}_page_${{i+1}}.html` : `${{title}}.html`;
                a.click();
                window.URL.revokeObjectURL(url);
            }});
            
            showMessage('下载完成!', 'success');
        }}
        
        // ===== 配置功能 =====
        async function saveConfig() {{
            const config = {{
                template: {{
                    page_width: parseInt(document.getElementById('pageWidth').value),
                    page_height: parseInt(document.getElementById('pageHeight').value),
                    max_chars_per_page: parseInt(document.getElementById('maxChars').value),
                    font_size: document.getElementById('fontSize').value,
                    current_template: document.getElementById('templateSelect').value
                }},
                models: {{
                    ollama: {{
                        url: document.getElementById('ollamaUrl').value
                    }},
                    openai: {{
                        api_key: document.getElementById('openaiKey').value
                    }},
                    anthropic: {{
                        api_key: document.getElementById('anthropicKey').value
                    }}
                }}
            }};
            
            try {{
                const response = await fetch('/api/save-config', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify(config)
                }});
                
                if (response.ok) {{
                    showMessage('配置保存成功!', 'success');
                }}
            }} catch (error) {{
                showMessage('保存失败: ' + error.message, 'error');
            }}
        }}
        
        async function loadConfig() {{
            try {{
                const response = await fetch('/api/get-config');
                const config = await response.json();
                
                if (config.template) {{
                    document.getElementById('pageWidth').value = config.template.page_width || 1200;
                    document.getElementById('pageHeight').value = config.template.page_height || 1600;
                    document.getElementById('maxChars').value = config.template.max_chars_per_page || 3000;
                    document.getElementById('fontSize').value = config.template.font_size || '16px';
                }}
                
                if (config.models) {{
                    if (config.models.ollama) {{
                        document.getElementById('ollamaUrl').value = config.models.ollama.url || '';
                    }}
                    if (config.models.openai) {{
                        document.getElementById('openaiKey').value = config.models.openai.api_key || '';
                    }}
                    if (config.models.anthropic) {{
                        document.getElementById('anthropicKey').value = config.models.anthropic.api_key || '';
                    }}
                }}
                
                showMessage('配置加载成功!', 'success');
            }} catch (error) {{
                showMessage('加载失败: ' + error.message, 'error');
            }}
        }}
        
        // ===== 工具函数 =====
        function showMessage(msg, type) {{
            const el = document.getElementById('message');
            el.textContent = msg;
            el.className = 'message ' + type;
            el.style.display = 'block';
            setTimeout(() => el.style.display = 'none', 3000);
        }}
        
        function showLoading(show, text = '处理中...') {{
            document.getElementById('loading').style.display = show ? 'block' : 'none';
            if (show) {{
                document.getElementById('loadingText').textContent = text;
            }}
        }}
        
        // 页面加载时初始化
        loadConfig();
        updateTemplateSelect();
    </script>
</body>
</html>
    '''

# ===== API路由 =====

@app.route('/api/templates/list', methods=['GET'])
def api_templates_list():
    """获取模板列表"""
    templates = [f.stem for f in TEMPLATES_DIR.glob("*.html")]
    return jsonify({'templates': templates})

@app.route('/api/templates/get/<name>', methods=['GET'])
def api_templates_get(name):
    """获取模板内容"""
    try:
        template_path = TEMPLATES_DIR / f"{name}.html"
        if not template_path.exists():
            return jsonify({'success': False, 'error': '模板不存在'}), 404
        
        content = template_path.read_text(encoding='utf-8')
        return jsonify({'success': True, 'content': content})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/templates/create', methods=['POST'])
def api_templates_create():
    """创建新模板"""
    try:
        data = request.json
        name = data.get('name', '').strip()
        
        if not name:
            return jsonify({'success': False, 'error': '模板名称不能为空'}), 400
        
        # 清理文件名
        name = re.sub(r'[^\w\s-]', '', name)
        
        template_path = TEMPLATES_DIR / f"{name}.html"
        if template_path.exists():
            return jsonify({'success': False, 'error': '模板已存在'}), 400
        
        # 使用默认模板创建
        template_path.write_text(DEFAULT_TEMPLATE_HTML, encoding='utf-8')
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/templates/save', methods=['POST'])
def api_templates_save():
    """保存模板"""
    try:
        data = request.json
        name = data.get('name', '').strip()
        content = data.get('content', '')
        
        if not name or not content:
            return jsonify({'success': False, 'error': '参数不完整'}), 400
        
        template_path = TEMPLATES_DIR / f"{name}.html"
        template_path.write_text(content, encoding='utf-8')
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/templates/validate', methods=['POST'])
def api_templates_validate():
    """验证模板"""
    try:
        data = request.json
        content = data.get('content', '')
        
        errors = []
        
        # 检查必须包含的变量
        if '{{ title }}' not in content:
            errors.append('缺少 {{ title }} 变量')
        
        if '{{ content' not in content:
            errors.append('缺少 {{ content|safe }} 变量')
        elif '|safe' not in content:
            errors.append('content 变量必须使用 |safe 过滤器')
        
        # 检查HTML结构
        if '<!DOCTYPE html>' not in content:
            errors.append('缺少 <!DOCTYPE html> 声明')
        
        if '<html' not in content:
            errors.append('缺少 <html> 标签')
        
        # 尝试解析Jinja2模板
        try:
            Template(content)
        except Exception as e:
            errors.append(f'Jinja2模板语法错误: {str(e)}')
        
        return jsonify({
            'valid': len(errors) == 0,
            'errors': errors
        })
    except Exception as e:
        return jsonify({'valid': False, 'errors': [str(e)]}), 400

@app.route('/api/templates/duplicate', methods=['POST'])
def api_templates_duplicate():
    """复制模板"""
    try:
        data = request.json
        source = data.get('source', '').strip()
        target = data.get('target', '').strip()
        
        if not source or not target:
            return jsonify({'success': False, 'error': '参数不完整'}), 400
        
        source_path = TEMPLATES_DIR / f"{source}.html"
        target_path = TEMPLATES_DIR / f"{target}.html"
        
        if not source_path.exists():
            return jsonify({'success': False, 'error': '源模板不存在'}), 404
        
        if target_path.exists():
            return jsonify({'success': False, 'error': '目标模板已存在'}), 400
        
        content = source_path.read_text(encoding='utf-8')
        target_path.write_text(content, encoding='utf-8')
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/templates/delete/<name>', methods=['DELETE'])
def api_templates_delete(name):
    """删除模板"""
    try:
        if name == 'default':
            return jsonify({'success': False, 'error': '不能删除默认模板'}), 400
        
        template_path = TEMPLATES_DIR / f"{name}.html"
        if not template_path.exists():
            return jsonify({'success': False, 'error': '模板不存在'}), 404
        
        template_path.unlink()
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/get-config', methods=['GET'])
def api_get_config():
    """获取配置"""
    return jsonify(config)

@app.route('/api/save-config', methods=['POST'])
def api_save_config():
    """保存配置"""
    global config
    try:
        new_config = request.json
        
        if 'template' in new_config:
            config['template'].update(new_config['template'])
        
        if 'models' in new_config:
            if 'ollama' in new_config['models']:
                config['models']['ollama'].update(new_config['models']['ollama'])
            if 'openai' in new_config['models']:
                config['models']['openai'].update(new_config['models']['openai'])
            if 'anthropic' in new_config['models']:
                config['models']['anthropic'].update(new_config['models']['anthropic'])
        
        save_config(config)
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/auto-title', methods=['POST'])
def api_auto_title():
    """自动提取标题"""
    try:
        data = request.json
        markdown_content = data.get('markdown', '')
        ai_model = data.get('ai_model', '')
        
        if not ai_model:
            return jsonify({'success': False, 'error': '未选择AI模型'}), 400
        
        if ':' in ai_model:
            model_type, model_name = ai_model.split(':', 1)
        else:
            model_type = ai_model
            model_name = None
        
        result = AIProcessor.auto_extract_title(markdown_content, model_type, model_name)
        
        return jsonify({
            'success': True,
            'title': result['title'],
            'subtitle': result.get('subtitle', '')
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/convert', methods=['POST'])
def api_convert():
    """转换Markdown为HTML"""
    try:
        data = request.json
        title = data.get('title', 'Document')
        subtitle = data.get('subtitle', '')
        markdown_content = data.get('markdown', '')
        enable_paging = data.get('enable_paging', False)
        max_chars = data.get('max_chars', config['template']['max_chars_per_page'])
        template_name = data.get('template_name', 'default')
        
        # 加载指定模板
        template_path = TEMPLATES_DIR / f"{template_name}.html"
        if template_path.exists():
            template_content = template_path.read_text(encoding='utf-8')
            converter.template = Template(template_content)
        else:
            converter.template = Template(DEFAULT_TEMPLATE_HTML)
        
        pages = []
        
        if enable_paging and len(markdown_content) > max_chars:
            content_pages = converter.split_content(markdown_content, max_chars)
            
            for i, page_content in enumerate(content_pages, 1):
                html = converter.md_to_html(
                    page_content, 
                    title, 
                    subtitle, 
                    page_num=i, 
                    total_pages=len(content_pages)
                )
                pages.append(html)
        else:
            html = converter.md_to_html(markdown_content, title, subtitle)
            pages.append(html)
        
        return jsonify({
            'success': True,
            'pages': pages,
            'page_count': len(pages)
        })
    except Exception as e:
        print(f"Convert error: {e}")
        print(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/export-png', methods=['POST'])
def api_export_png():
    """导出为PNG"""
    try:
        data = request.json
        pages = data.get('pages', [])
        title = data.get('title', 'document')
        
        # 清理文件名
        safe_title = re.sub(r'[^\w\s-]', '', title).strip()
        safe_title = re.sub(r'[-\s]+', '_', safe_title)
        if not safe_title:
            safe_title = 'document'
        
        if not pages:
            return jsonify({'success': False, 'error': '没有页面可导出'}), 400
        
        # 检查Playwright
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return jsonify({
                'success': False,
                'error': 'Playwright未安装。请运行: pip install playwright && playwright install chromium'
            }), 500
        
        try:
            exported_files = []
            
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page(viewport={
                    "width": config['template']['page_width'],
                    "height": config['template']['page_height']
                })
                
                for i, html_content in enumerate(pages, 1):
                    temp_html = OUTPUT_DIR / f"{safe_title}_temp_{i}.html"
                    temp_html.write_text(html_content, encoding='utf-8')
                    
                    page.goto(f"file://{temp_html.absolute()}")
                    page.wait_for_load_state('networkidle')
                    
                    if len(pages) > 1:
                        png_name = f"{safe_title}_page_{i}.png"
                    else:
                        png_name = f"{safe_title}.png"
                    
                    png_path = OUTPUT_DIR / png_name
                    page.screenshot(path=str(png_path), full_page=True)
                    
                    exported_files.append(png_name)
                    
                    try:
                        temp_html.unlink()
                    except:
                        pass
                
                browser.close()
            
            return jsonify({
                'success': True,
                'files': exported_files,
                'count': len(exported_files)
            })
            
        except Exception as e:
            print(f"PNG export error: {e}")
            print(traceback.format_exc())
            return jsonify({
                'success': False,
                'error': f'PNG导出失败: {str(e)}'
            }), 500
            
    except Exception as e:
        print(f"Export error: {e}")
        print(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/download/<filename>')
def api_download(filename):
    """下载文件"""
    try:
        filepath = OUTPUT_DIR / filename
        if filepath.exists():
            return send_file(
                filepath,
                as_attachment=True,
                download_name=filename
            )
        return jsonify({'error': '文件不存在'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 400


def main():
    parser = argparse.ArgumentParser(description='AI增强 Markdown to HTML/PNG 转换工具')
    parser.add_argument('--port', type=int, default=5000, help='Flask服务器端口')
    parser.add_argument('--host', default='127.0.0.1', help='Flask服务器主机')
    
    args = parser.parse_args()
    
    print(f"🚀 启动服务器: http://{args.host}:{args.port}")
    print(f"📁 输出目录: {OUTPUT_DIR.absolute()}")
    print(f"⚙️  配置文件: {CONFIG_FILE.absolute()}")
    
    app.run(host=args.host, port=args.port, debug=True)

if __name__ == '__main__':
    main()