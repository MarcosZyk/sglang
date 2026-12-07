from pathlib import Path
from transformers import AutoTokenizer

model=Path("/workspace/models/Kimi-Linear-48B-A3B-Instruct")
tokenizer=AutoTokenizer.from_pretrained(str(model),trust_remote_code=True)
block="材料记录：这段文字只用于测试长上下文推理。服务器会先处理输入，再逐个生成输出；记录中的地点、日期和人物均无特殊含义。"
for count in (100,150,200,250,300):
    prompt="请阅读下面的材料，并回答最后的问题。\n"+block*count+"\n最后一条记录：实验代号是蓝色彗星-731。问题：实验代号是什么？只回答代号。"
    print(count,len(tokenizer.encode(prompt)),flush=True)
