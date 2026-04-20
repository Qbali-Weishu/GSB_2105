import networkx as nx
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backend_bases import MouseEvent
from typing import Dict, List, Tuple, Optional
import numpy as np
import platform

class NetworkVisualizer:
    def __init__(self):
        self.graph = None
        self.core_products = []
        self.high_value_pairs = []
        self.products = []
        self.lift_matrix = None
        self.product_index = {}
        self.pos = None
        self.fig = None
        self.ax = None
        self._setup_chinese_font()
        
    def _setup_chinese_font(self):
        system = platform.system()
        
        font_candidates = []
        
        if system == 'Darwin':
            font_candidates = [
                'Hiragino Sans GB',
                'PingFang SC',
                'PingFang TC',
                'STHeiti',
                'Arial Unicode MS',
            ]
        elif system == 'Windows':
            font_candidates = [
                'Microsoft YaHei',
                'SimHei',
                'SimSun',
            ]
        else:
            font_candidates = [
                'WenQuanYi Zen Hei',
                'Noto Sans CJK SC',
            ]
        
        font_found = False
        for font_name in font_candidates:
            try:
                font_prop = matplotlib.font_manager.FontProperties(family=font_name)
                font_file = matplotlib.font_manager.findfont(font_prop)
                if font_file and 'DejaVu' not in font_file:
                    plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                    plt.rcParams['axes.unicode_minus'] = False
                    print(f"已设置中文字体: {font_name}")
                    font_found = True
                    break
            except Exception:
                continue
        
        if not font_found:
            print("警告: 未找到中文字体，中文可能显示为方框")
            print("建议安装中文字体，如:")
            print("  - macOS: Hiragino Sans GB (系统自带)")
            print("  - Windows: Microsoft YaHei (系统自带)")
            print("  - Linux: WenQuanYi Zen Hei 或 Noto Sans CJK SC")
        
    def initialize_graph(self, products: List[str], lift_matrix: np.ndarray, 
                          product_index: Dict[str, int],
                          min_lift_threshold: float = 1.0):
        self.products = products
        self.lift_matrix = lift_matrix
        self.product_index = product_index
        
        self.graph = nx.Graph()
        
        for product in products:
            self.graph.add_node(product)
        
        n_products = len(products)
        edges_added = 0
        for i in range(n_products):
            for j in range(i + 1, n_products):
                lift = lift_matrix[i][j]
                if lift > min_lift_threshold:
                    self.graph.add_edge(
                        products[i], 
                        products[j], 
                        weight=lift
                    )
                    edges_added += 1
        
        print(f"已创建网络图: {len(self.graph.nodes())} 个节点, {edges_added} 条边 (提升度 > {min_lift_threshold})")
        
        return self.graph
    
    def filter_graph_by_lift(self, min_lift: float = 1.5, top_n_edges: Optional[int] = None):
        if self.graph is None:
            raise ValueError("请先调用 initialize_graph 方法初始化图")
        
        edges_to_remove = []
        edges_with_lift = []
        
        for u, v, data in self.graph.edges(data=True):
            lift = data.get('weight', 0)
            if lift < min_lift:
                edges_to_remove.append((u, v))
            else:
                edges_with_lift.append((u, v, lift))
        
        if top_n_edges is not None and len(edges_with_lift) > top_n_edges:
            edges_with_lift.sort(key=lambda x: -x[2])
            edges_to_keep = set((u, v) for u, v, _ in edges_with_lift[:top_n_edges])
            
            for u, v, _ in edges_with_lift[top_n_edges:]:
                if (u, v) not in edges_to_keep and (v, u) not in edges_to_keep:
                    edges_to_remove.append((u, v))
        
        self.graph.remove_edges_from(edges_to_remove)
        
        nodes_to_remove = [node for node, degree in dict(self.graph.degree()).items() if degree == 0]
        if nodes_to_remove:
            print(f"移除孤立节点: {nodes_to_remove}")
            self.graph.remove_nodes_from(nodes_to_remove)
        
        print(f"筛选后: {len(self.graph.nodes())} 个节点, {len(self.graph.edges())} 条边")
        
        return self.graph
    
    def set_highlight_items(self, core_products: List[Tuple], 
                            high_value_pairs: List[Tuple]):
        self.core_products = core_products
        self.high_value_pairs = high_value_pairs
        
    def _on_hover(self, event: MouseEvent):
        if event.inaxes is None:
            return
        
        if self.pos is None:
            return
        
        for node in self.graph.nodes():
            x, y = self.pos[node]
            distance = np.sqrt((event.xdata - x)**2 + (event.ydata - y)**2)
            
            if distance < 0.05:
                print(f"\n节点: {node}")
                print(f"  关联商品:")
                for neighbor in self.graph.neighbors(node):
                    edge_data = self.graph.get_edge_data(node, neighbor)
                    lift = edge_data.get('weight', 0)
                    print(f"    - {neighbor} (提升度: {lift:.4f})")
                return
        
        for u, v in self.graph.edges():
            x1, y1 = self.pos[u]
            x2, y2 = self.pos[v]
            
            line_dist = abs((y2 - y1) * event.xdata - (x2 - x1) * event.ydata + x2 * y1 - y2 * x1)
            line_dist /= np.sqrt((y2 - y1)**2 + (x2 - x1)**2) if (x2 - x1)**2 + (y2 - y1)**2 > 0 else 1
            
            if line_dist < 0.02:
                edge_data = self.graph.get_edge_data(u, v)
                lift = edge_data.get('weight', 0)
                print(f"\n边: {u} - {v}")
                print(f"  提升度: {lift:.4f}")
                return
    
    def generate_network_plot(self, title: str = "商品关联网络图", 
                               figsize: Tuple[int, int] = (16, 12),
                               save_path: Optional[str] = None,
                               show_plot: bool = True,
                               min_lift_for_display: float = 1.2,
                               top_edges: Optional[int] = 50,
                               enable_hover: bool = True):
        if self.graph is None:
            raise ValueError("请先调用 initialize_graph 方法初始化图")
        
        if min_lift_for_display > 1.0 or top_edges is not None:
            self.filter_graph_by_lift(min_lift=min_lift_for_display, top_n_edges=top_edges)
        
        if len(self.graph.nodes()) == 0:
            print("警告: 没有符合条件的节点可显示")
            return None
        
        self.fig, self.ax = plt.subplots(figsize=figsize)
        
        k_value = max(1.0, 3.0 / np.sqrt(len(self.graph.nodes())))
        self.pos = nx.spring_layout(
            self.graph, 
            k=k_value, 
            iterations=200, 
            seed=42,
            weight='weight'
        )
        
        core_product_names = [p[0] for p in self.core_products]
        core_product_dict = {p[0]: (i + 1, p[1]) for i, p in enumerate(self.core_products)}
        
        high_value_pair_set = set()
        for p1, p2, _ in self.high_value_pairs:
            high_value_pair_set.add((p1, p2))
            high_value_pair_set.add((p2, p1))
        
        node_colors = []
        node_sizes = []
        node_labels = {}
        
        for node in self.graph.nodes():
            if node in core_product_dict:
                rank, score = core_product_dict[node]
                if rank == 1:
                    node_colors.append('#FF4500')
                elif rank == 2:
                    node_colors.append('#FF6347')
                elif rank == 3:
                    node_colors.append('#FF7F50')
                elif rank == 4:
                    node_colors.append('#FF9966')
                else:
                    node_colors.append('#FFB380')
                node_sizes.append(3000 - (rank - 1) * 400)
                node_labels[node] = f"{node}\n(Rank {rank})"
            else:
                node_colors.append('#6B8E23')
                node_sizes.append(1200)
                node_labels[node] = node
        
        edge_colors = []
        edge_widths = []
        edge_alphas = []
        
        max_lift = max([data.get('weight', 1) for _, _, data in self.graph.edges(data=True)]) if self.graph.edges() else 1
        
        for u, v, data in self.graph.edges(data=True):
            lift = data.get('weight', 1)
            
            if (u, v) in high_value_pair_set:
                edge_colors.append('#DC143C')
                edge_widths.append(4)
                edge_alphas.append(0.9)
            else:
                normalized_lift = lift / max_lift if max_lift > 0 else 0.5
                
                if normalized_lift > 0.7:
                    edge_colors.append('#FF8C00')
                elif normalized_lift > 0.4:
                    edge_colors.append('#4682B4')
                else:
                    edge_colors.append('#87CEEB')
                
                edge_widths.append(1.5 + normalized_lift * 2)
                edge_alphas.append(0.4 + normalized_lift * 0.4)
        
        nx.draw_networkx_nodes(
            self.graph, self.pos,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.85,
            ax=self.ax
        )
        
        nx.draw_networkx_edges(
            self.graph, self.pos,
            edge_color=edge_colors,
            width=edge_widths,
            alpha=edge_alphas,
            ax=self.ax
        )
        
        nx.draw_networkx_labels(
            self.graph, self.pos,
            labels=node_labels,
            font_size=10,
            font_weight='bold',
            ax=self.ax
        )
        
        legend_elements = [
            mpatches.Patch(color='#FF4500', label='Top 1 核心引流商品'),
            mpatches.Patch(color='#FF6347', label='Top 2 核心引流商品'),
            mpatches.Patch(color='#FF7F50', label='Top 3 核心引流商品'),
            mpatches.Patch(color='#6B8E23', label='普通商品'),
            plt.Line2D([0], [0], color='#DC143C', linewidth=4, label='高价值捆绑组合'),
            plt.Line2D([0], [0], color='#FF8C00', linewidth=3, label='强关联 (高提升度)'),
            plt.Line2D([0], [0], color='#4682B4', linewidth=2, label='中等关联'),
            plt.Line2D([0], [0], color='#87CEEB', linewidth=1, label='弱关联')
        ]
        
        self.ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
        
        info_text = f"网络图统计信息：\n"
        info_text += f"• 总商品数: {len(self.products)}\n"
        info_text += f"• 显示节点数: {len(self.graph.nodes())}\n"
        info_text += f"• 显示边数: {len(self.graph.edges())}\n"
        info_text += f"• 最小提升度阈值: {min_lift_for_display}\n"
        
        if self.core_products:
            info_text += "\n核心引流商品：\n"
            for i, (product, score, _) in enumerate(self.core_products, 1):
                info_text += f"  {i}. {product}\n"
        
        if self.high_value_pairs:
            info_text += "\n高价值捆绑组合 Top 3：\n"
            for i, (p1, p2, lift) in enumerate(self.high_value_pairs[:3], 1):
                info_text += f"  {i}. {p1} & {p2} (提升度: {lift:.2f})\n"
        
        info_text += "\n操作提示：\n"
        info_text += "• 鼠标悬停在节点或边上可查看详情\n"
        info_text += "• 关闭窗口可继续执行\n"
        
        plt.figtext(0.02, 0.02, info_text, fontsize=9, 
                   verticalalignment='bottom',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        self.ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        self.ax.axis('off')
        plt.tight_layout()
        
        if enable_hover and show_plot:
            self.fig.canvas.mpl_connect('motion_notify_event', self._on_hover)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            print(f"网络图已保存到：{save_path}")
        
        if show_plot:
            print("\n正在显示交互网络图...")
            print("鼠标悬停在节点或边上可查看详情")
            print("关闭窗口后继续...")
            plt.show()
        else:
            plt.close()
        
        return self.fig
    
    def generate_interactive_network(self, title: str = "交互式商品关联网络图",
                                      min_lift: float = 1.2,
                                      top_edges: int = 60):
        return self.generate_network_plot(
            title=title,
            show_plot=True,
            min_lift_for_display=min_lift,
            top_edges=top_edges,
            enable_hover=True
        )
    
    def generate_summary_report(self, output_path: Optional[str] = None,
                                core_method: str = 'pagerank') -> str:
        report = "=" * 80 + "\n"
        report += "商品关联分析报告\n"
        report += "=" * 80 + "\n\n"
        
        report += "一、分析方法说明\n"
        report += "-" * 40 + "\n"
        report += "• 关联强度计算：使用提升度(Lift)\n"
        report += "  - 提升度 > 1 表示正相关\n"
        report += "  - 提升度 = 1 表示独立\n"
        report += "  - 提升度 < 1 表示负相关\n"
        
        if core_method == 'pagerank':
            report += "• 核心商品识别：PageRank算法\n"
            report += "  - 基于商品关联网络的链接结构\n"
            report += "  - 考虑关联的数量和质量\n"
        elif core_method == 'weighted':
            report += "• 核心商品识别：加权总强度\n"
            report += "  - 所有关联提升度的总和\n"
        else:
            report += "• 核心商品识别：关联数量计数\n"
        
        report += "\n二、核心引流商品分析\n"
        report += "-" * 40 + "\n"
        report += "核心引流商品是指在关联网络中最重要的商品，这些商品通常具有较高的\n"
        report += "引流价值，可以作为促销活动的核心产品。\n\n"
        
        if self.core_products:
            for i, (product, score, _) in enumerate(self.core_products, 1):
                report += f"  {i}. {product}\n"
                if core_method == 'pagerank':
                    report += f"     • PageRank得分：{score:.6f}\n"
                elif core_method == 'weighted':
                    report += f"     • 加权总强度：{score:.4f}\n"
                else:
                    report += f"     • 关联商品数量：{score}\n"
                report += "\n"
        
        report += "三、高价值捆绑组合分析\n"
        report += "-" * 40 + "\n"
        report += "高价值捆绑组合是指提升度最高的商品对，提升度越高表示关联越强。\n\n"
        
        if self.high_value_pairs:
            for i, (p1, p2, lift) in enumerate(self.high_value_pairs, 1):
                report += f"  {i}. {p1} & {p2}\n"
                report += f"     • 提升度(Lift)：{lift:.4f}\n"
                
                if lift > 3:
                    strength_desc = "极强关联"
                elif lift > 2:
                    strength_desc = "强关联"
                elif lift > 1.5:
                    strength_desc = "中等关联"
                else:
                    strength_desc = "弱关联"
                
                report += f"     • 关联强度：{strength_desc}\n"
                report += f"     • 推荐策略：将{p1}与{p2}捆绑销售，或在{p1}附近陈列{p2}\n\n"
        
        report += "四、网络图说明\n"
        report += "-" * 40 + "\n"
        report += "• 节点大小：核心引流商品节点更大\n"
        report += "• 节点颜色：\n"
        report += "  - 深红色(#FF4500)：Top 1 核心商品\n"
        report += "  - 红色系：Top 2-5 核心商品\n"
        report += "  - 绿色(#6B8E23)：普通商品\n"
        report += "• 边的粗细：提升度越高，边越粗\n"
        report += "• 边的颜色：\n"
        report += "  - 深红色(#DC143C)：高价值捆绑组合\n"
        report += "  - 橙色(#FF8C00)：强关联\n"
        report += "  - 蓝色(#4682B4)：中等关联\n"
        report += "  - 浅蓝色(#87CEEB)：弱关联\n\n"
        
        report += "五、建议行动\n"
        report += "-" * 40 + "\n"
        report += "1. 核心商品策略：\n"
        report += "   • 将Top核心商品作为促销活动的引流产品\n"
        report += "   • 在核心商品附近陈列其强关联商品\n"
        report += "   • 设计以核心商品为中心的套餐\n\n"
        
        report += "2. 捆绑销售策略：\n"
        report += "   • 对高提升度的商品对进行捆绑定价\n"
        report += "   • 设置买A送B或组合优惠活动\n"
        report += "   • 在货架上临近陈列强关联商品\n\n"
        
        report += "3. 个性化推荐：\n"
        report += "   • 根据顾客购物车中的商品推荐强关联商品\n"
        report += "   • 在收银台推荐高提升度的小商品\n\n"
        
        report += "=" * 80 + "\n"
        report += "报告生成完毕\n"
        report += "=" * 80 + "\n"
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"分析报告已保存到：{output_path}")
        
        return report

if __name__ == "__main__":
    from data_generator import SalesDataGenerator
    from association_analysis import AssociationAnalyzer
    
    generator = SalesDataGenerator(seed=42)
    df = generator.generate_receipts(num_receipts=500)
    
    analyzer = AssociationAnalyzer()
    results = analyzer.run_analysis(df, core_method='pagerank')
    
    visualizer = NetworkVisualizer()
    visualizer.initialize_graph(
        results["products"],
        results["lift_matrix"],
        results["product_index"],
        min_lift_threshold=1.0
    )
    visualizer.set_highlight_items(
        results["core_products"],
        results["high_value_pairs"]
    )
    
    print("生成网络图...")
    fig = visualizer.generate_network_plot(
        title="商品关联网络图（500张小票数据分析）",
        save_path="product_network.png",
        show_plot=False,
        min_lift_for_display=1.2,
        top_edges=50
    )
    
    print("\n生成分析报告...")
    report = visualizer.generate_summary_report(
        output_path="analysis_report.txt",
        core_method=results.get("core_method", "pagerank")
    )
    print(report)
