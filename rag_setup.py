# rag_setup.py
# RAG知识库构建脚本
# 用于构建基于锂电池设备制造领域的知识检索系统
# 支持文本、Markdown、PDF文档的加载、分块和向量化存储

import os
import glob
from pathlib import Path
from langchain.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import Chroma

# 1. 路径配置
# KB_PATH: 知识源文件目录，存放待处理的文档
# DB_PATH: 向量数据库持久化存储路径
KB_PATH = Path(__file__).with_name("rag_source").resolve()      # 绝对路径
DB_PATH = Path(__file__).with_name("memory").resolve() / "vector_store"

# 2. 扫描文档文件
# 递归扫描rag_source目录下的所有支持的文档格式
# 支持的格式：.txt, .md, .pdf
all_files = list(KB_PATH.rglob("*.txt")) + \
            list(KB_PATH.rglob("*.md"))  + \
            list(KB_PATH.rglob("*.pdf"))
print("📁 扫描到的文件：", all_files)

# 3. 加载文档内容
# 根据文件类型选择合适的加载器
# TextLoader用于文本和Markdown文件，PyPDFLoader用于PDF文件
docs = []
for file in all_files:
    try:
        if file.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file))
        else:
            loader = TextLoader(str(file), encoding="utf-8")
        docs.extend(loader.load())
    except Exception as e:
        print(f"⚠️ 加载失败 {file}: {e}")

print("📄 成功加载文档数：", len(docs))
if not docs:
    print("❌ 没有加载到任何文档，请检查文件扩展名和路径！")
    exit(0)

# 4. 文档分块处理
# 使用递归字符文本分割器，将大文档分割成小块
# chunk_size=500: 每个文本块约500字符
# chunk_overlap=50: 块之间重叠50字符，保持语义连续性
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print("✂️ 分块完成，共生成", len(chunks), "个文本块")

# 5. 向量化并构建知识库
# 使用本地Sentence Transformer模型进行文本向量化
# Chroma作为向量数据库存储向量化后的文本块
embedding = SentenceTransformerEmbeddings(
    model_name = r"D:\agent"  # 使用本地预训练模型路径
)
vectorstore = Chroma.from_documents(
    chunks,
    embedding,
    persist_directory=str(DB_PATH)  # 指定持久化存储路径
)
vectorstore.persist()  # 确保数据持久化到磁盘
print("✅ 知识库构建完成！")