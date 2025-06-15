import os
from agents_modules.memory.working_memory import WorkingMemory  # 假设你保存为 working_memory.py
from agents_modules.memory.constants import DEFAULT_CFG

# 创建实例（自动连接 Redis + 加载 FAISS 向量库）
wm = WorkingMemory(cfg=DEFAULT_CFG)

# 清空历史，确保干净环境
wm.clear_history()

# === 添加对话信息 ===
wm.add_message("user", "我想了解光合作用的基本过程。")
wm.add_message("ai", "光合作用是植物利用阳光将二氧化碳和水转化为葡萄糖的过程。")

# === 添加 scratchpad 临时推理 ===
wm.append_scratchpad("中间产物可能是ATP？")
wm.append_scratchpad("还需验证氧气释放在哪一阶段。")

# === 添加非对话型（外部感知）文本 ===
wm.add_sensory("教科书内容：光合作用包括光反应和暗反应两个阶段。")

# === 查询相似记忆（向量检索） ===
print("🔍 查询：光反应")
for r in wm.query("光反应", k=2):
    print(r)

# === 打印当前聊天历史（短时 WM） ===
print("\n💬 聊天历史：")
print(wm.get_history())

# === 打印当前 scratchpad 内容 ===
print("\n🧠 Scratchpad 内容：")
print(wm.get_scratchpad())

# === 清理低频向量（访问次数 < 1.2）===
removed = wm.cleanup()
print(f"\n🧹 清理了 {removed} 条低访问向量记忆")

# === 保存和恢复短时 WM ===
wm.dump_wm("session1")
wm.clear_history()  # 模拟进程崩溃
wm.load_wm("session1")
print("\n♻️ 恢复后的短时记忆：")
print(wm.get_scratchpad())
