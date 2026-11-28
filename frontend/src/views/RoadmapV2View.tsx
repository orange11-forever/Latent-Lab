export function RoadmapV2View() {
  return (
    <div>
      <h1>
        <span>注意力热力图与层激活探针</span>
        <span className="tag">第二版 (v2) 路线说明</span>
      </h1>
      <div className="sub">
        第一版聚焦打通真实实验闭环（Ollama 推理耗时对照 + PyTorch 训练曲线对照 + 保存重开）；本页说明第二版接入模型内部推理探针时的边界与规则。
      </div>

      <div className="card" style={{ marginBottom: 14 }}>
        <h3>为什么第一版不在这里放模拟热力图？</h3>
        <div className="note info">
          Latent Lab 的核心原则是<b>「每张图都必须来自真实测得的运行记录，采不到就留空并说明原因」</b>。在接入 HuggingFace / PyTorch 推理权重前，工作台绝不用演示数据冒充真实注意力分布。
        </div>
      </div>

      <div className="grid g2">
        <div className="card">
          <h3>第二版将接入的采集能力（PyTorch 推理链路）</h3>
          <div className="kv" style={{ gridTemplateColumns: "130px 1fr" }}>
            <span className="k">层激活统计</span>
            <span>通过 PyTorch forward hook 按层记录隐藏状态的均值、标准差、L2 范数与稀疏度</span>
            <span className="k">注意力权重热力图</span>
            <span>以 eager attention 模式导出 [layer, head, query_tok, key_tok] 权重矩阵并存为独立张量快照</span>
            <span className="k">Token 级下钻</span>
            <span>点选任意 token、层号与注意力头，查看它对上下文各位置的权重分配</span>
          </div>
        </div>

        <div className="card">
          <h3>严格遵守的两条边界</h3>
          <div className="note warn" style={{ marginBottom: 10 }}>
            <b>1. 链路隔离：</b>即使在 PyTorch 中加载同名千问模型、输入同一句提示词，采到的注意力也只属于那次 PyTorch 运行，绝不贴回 Ollama 的运行记录上。
          </div>
          <div className="note warn">
            <b>2. 可视化 ≠ 因果解释：</b>注意力热力图展示的是权重数值分布，不能单凭它断言模型为什么给出某个答案。
          </div>
        </div>
      </div>
    </div>
  );
}
