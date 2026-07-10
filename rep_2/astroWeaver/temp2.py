import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# 设置绘图风格
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['Arial']  # 建议使用学术常用字体
plt.rcParams['axes.unicode_minus'] = False

# 挑选代表性模型数据
models = ['Llama-3.2-3b', 'Qwen3-32b','Llama-3.3-70b', 'DeepSeek-v3.1' , 'GPT-5-mini']
closed_book = [37.56, 38.06, 49.25, 42.57, 71.29]
rag_mode = [61.77, 78.30, 80.47, 77.13, 91.82]

x = np.arange(len(models))  # 标签位置
width = 0.35  # 柱状图宽度

fig, ax = plt.subplots(figsize=(10, 6))

# 绘制柱状图 - 使用高级配色
# #8E9775 (灰绿) 和 #E28743 (暖橙) 很有学术质感
rects1 = ax.bar(x - width/2, closed_book, width, label='Closed-book (No-RAG)',
                color='#AAB8C2', edgecolor='white', linewidth=1)
rects2 = ax.bar(x + width/2, rag_mode, width, label='RAG Mode',
                color='#4A90E2', edgecolor='white', linewidth=1)

# 添加标题和标签
ax.set_ylabel('Overall Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title(' Closed-book vs. RAG Mode on AstroRAG-600',
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.legend(frameon=True, loc='upper left', fontsize=10)

# 在柱状图上方标注数值
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3点垂直偏移
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

autolabel(rects1)
autolabel(rects2)

# 添加增益箭头或标注 (可选，突出显示增益最大的)
for i in range(len(models)):
    gain = rag_mode[i] - closed_book[i]
    ax.text(i, rag_mode[i] + 6, f'+{gain:.1f}%', ha='center',
            color='#D0021B', fontsize=10, fontweight='bold', style='italic')

# 调整布局
plt.ylim(0, 110) # 留出顶部空间给标注
fig.tight_layout()

# 保存图片
# plt.savefig('rag_boost_comparison.png', dpi=300)
plt.show()