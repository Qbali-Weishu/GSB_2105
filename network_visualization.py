import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Tuple, Optional
import numpy as np
import platform
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

class NetworkVisualizer:
    def __init__(self):
        self.graph = None
        self.core_products = []
        self.high_value_pairs = []
        self.products = []
        self.lift_matrix = None
        self.product_index = {}
        self.pos = None
        self._setup_chinese_font()
        
    def _setup_chinese_font(self):
        system = platform.system()
        
        font_candidates = []
        
        if system == 'Darwin':
            font_candidates = [
                'Hiragino Sans GB',
                'PingFang SC',
                'STHeiti',
            ]
        elif system == 'Windows':
            font_candidates = [
                'Microsoft YaHei',
                'SimHei',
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
    
    def _get_node_color_and_size(self, node, core_product_dict):
        if node in core_product_dict:
            rank, score = core_product_dict[node]
            if rank == 1:
                return '#FF4500', 35
            elif rank == 2:
                return '#FF6347', 32
            elif rank == 3:
                return '#FF7F50', 29
            elif rank == 4:
                return '#FF9966', 26
            else:
                return '#FFB380', 23
        else:
            return '#6B8E23', 20
    
    def _get_edge_color_and_width(self, u, v, lift, high_value_pair_set, max_lift):
        if (u, v) in high_value_pair_set or (v, u) in high_value_pair_set:
            return '#DC143C', 4.0
        
        normalized_lift = lift / max_lift if max_lift > 0 else 0.5
        
        if normalized_lift > 0.7:
            return '#FF8C00', 2.5
        elif normalized_lift > 0.4:
            return '#4682B4', 1.8
        else:
            return '#87CEEB', 1.2
    
    def generate_interactive_plot(self, title: str = "商品关联网络图",
                                   save_path: Optional[str] = None,
                                   min_lift_for_display: float = 1.2,
                                   top_edges: Optional[int] = 60,
                                   auto_open: bool = True):
        if self.graph is None:
            raise ValueError("请先调用 initialize_graph 方法初始化图")
        
        if min_lift_for_display > 1.0 or top_edges is not None:
            self.filter_graph_by_lift(min_lift=min_lift_for_display, top_n_edges=top_edges)
        
        if len(self.graph.nodes()) == 0:
            print("警告: 没有符合条件的节点可显示")
            return None
        
        k_value = max(0.5, 1.5 / np.sqrt(len(self.graph.nodes())))
        self.pos = nx.spring_layout(
            self.graph, 
            k=k_value, 
            iterations=300, 
            seed=42,
            weight='weight',
            scale=0.8
        )
        
        core_product_names = [p[0] for p in self.core_products]
        core_product_dict = {p[0]: (i + 1, p[1]) for i, p in enumerate(self.core_products)}
        
        high_value_pair_set = set()
        for p1, p2, _ in self.high_value_pairs:
            high_value_pair_set.add((p1, p2))
            high_value_pair_set.add((p2, p1))
        
        max_lift = max([data.get('weight', 1) for _, _, data in self.graph.edges(data=True)]) if self.graph.edges() else 1
        
        fig = go.Figure()
        
        edge_traces_by_type = {
            'high_value': [],
            'strong': [],
            'medium': [],
            'weak': []
        }
        
        for u, v, data in self.graph.edges(data=True):
            lift = data.get('weight', 0)
            color, width = self._get_edge_color_and_width(u, v, lift, high_value_pair_set, max_lift)
            
            x0, y0 = self.pos[u]
            x1, y1 = self.pos[v]
            
            edge_type = 'weak'
            if (u, v) in high_value_pair_set or (v, u) in high_value_pair_set:
                edge_type = 'high_value'
            else:
                normalized_lift = lift / max_lift if max_lift > 0 else 0.5
                if normalized_lift > 0.7:
                    edge_type = 'strong'
                elif normalized_lift > 0.4:
                    edge_type = 'medium'
            
            edge_trace = go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                line=dict(width=width, color=color),
                hoverinfo='text',
                text=f"<b>{u} - {v}</b><br>提升度: {lift:.4f}",
                mode='lines',
                showlegend=False,
                name=f"{u}-{v}"
            )
            edge_traces_by_type[edge_type].append(edge_trace)
        
        for edge_type in ['high_value', 'strong', 'medium', 'weak']:
            for trace in edge_traces_by_type[edge_type]:
                fig.add_trace(trace)
        
        node_trace_all = go.Scatter(
            x=[],
            y=[],
            mode='markers',
            marker=dict(
                showscale=False,
                colorscale='Viridis',
                reversescale=True,
                color=[],
                size=[],
                line=dict(width=2, color='white')
            ),
            hoverinfo='text',
            hovertext=[],
            text=[],
            textposition="middle center",
            showlegend=False
        )
        
        label_annotations = []
        
        for node in self.graph.nodes():
            x, y = self.pos[node]
            color, size = self._get_node_color_and_size(node, core_product_dict)
            
            neighbors = list(self.graph.neighbors(node))
            neighbor_info = ""
            for neighbor in neighbors:
                edge_data = self.graph.get_edge_data(node, neighbor)
                lift = edge_data.get('weight', 0)
                neighbor_info += f"<br>  • {neighbor} (提升度: {lift:.4f})"
            
            if node in core_product_dict:
                rank, score = core_product_dict[node]
                hover_text = f"<b>{node}</b><br>Rank: {rank}<br>PageRank: {score:.6f}"
            else:
                hover_text = f"<b>{node}</b>"
            
            hover_text += f"<br><br>关联商品 ({len(neighbors)}个):{neighbor_info}"
            
            node_trace_all['x'] = node_trace_all['x'] + (x,)
            node_trace_all['y'] = node_trace_all['y'] + (y,)
            node_trace_all['marker']['color'] = node_trace_all['marker']['color'] + (color,)
            node_trace_all['marker']['size'] = node_trace_all['marker']['size'] + (size,)
            node_trace_all['hovertext'] = node_trace_all['hovertext'] + (hover_text,)
            node_trace_all['text'] = node_trace_all['text'] + (node,)
            
            label_annotations.append(dict(
                x=x,
                y=y,
                xref='x',
                yref='y',
                text=f"<b>{node}</b>",
                showarrow=False,
                font=dict(
                    size=11,
                    color='#333333'
                ),
                bgcolor='rgba(255, 255, 255, 0.9)',
                bordercolor='rgba(200, 200, 200, 0.8)',
                borderwidth=1,
                borderpad=3
            ))
        
        fig.add_trace(node_trace_all)
        
        legend_traces = [
            go.Scatter(
                x=[None], y=[None],
                mode='markers',
                marker=dict(size=15, color='#FF4500', line=dict(width=2, color='white')),
                name='Top 1 核心商品',
                showlegend=True
            ),
            go.Scatter(
                x=[None], y=[None],
                mode='markers',
                marker=dict(size=14, color='#FF7F50', line=dict(width=2, color='white')),
                name='Top 2-5 核心商品',
                showlegend=True
            ),
            go.Scatter(
                x=[None], y=[None],
                mode='markers',
                marker=dict(size=12, color='#6B8E23', line=dict(width=1, color='white')),
                name='普通商品',
                showlegend=True
            ),
            go.Scatter(
                x=[None], y=[None],
                mode='lines',
                line=dict(width=4, color='#DC143C'),
                name='高价值捆绑组合',
                showlegend=True
            ),
            go.Scatter(
                x=[None], y=[None],
                mode='lines',
                line=dict(width=2.5, color='#FF8C00'),
                name='强关联 (Lift > 70% max)',
                showlegend=True
            ),
            go.Scatter(
                x=[None], y=[None],
                mode='lines',
                line=dict(width=1.8, color='#4682B4'),
                name='中等关联 (Lift > 40% max)',
                showlegend=True
            ),
            go.Scatter(
                x=[None], y=[None],
                mode='lines',
                line=dict(width=1.2, color='#87CEEB'),
                name='弱关联',
                showlegend=True
            )
        ]
        
        for trace in legend_traces:
            fig.add_trace(trace)
        
        fig.update_layout(
            title=dict(
                text=f"<b>{title}</b>",
                font=dict(size=22, color='#2C3E50', family='Arial, sans-serif'),
                x=0.5,
                y=0.98,
                xanchor='center',
                yanchor='top'
            ),
            showlegend=True,
            legend=dict(
                orientation='v',
                yanchor='middle',
                xanchor='right',
                x=1.02,
                y=0.5,
                font=dict(size=10, color='#333333'),
                bgcolor='rgba(255, 255, 255, 0.95)',
                bordercolor='rgba(200, 200, 200, 0.5)',
                borderwidth=1,
                itemclick='toggle',
                itemdoubleclick='toggleothers'
            ),
            hovermode='closest',
            hoverlabel=dict(
                bgcolor='rgba(50, 50, 50, 0.95)',
                font=dict(size=12, color='white'),
                bordercolor='rgba(100, 100, 100, 0.8)'
            ),
            margin=dict(l=60, r=180, t=100, b=60),
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                fixedrange=False,
                range=[-1.1, 1.1]
            ),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                fixedrange=False,
                range=[-1.1, 1.1]
            ),
            plot_bgcolor='#FAFAFA',
            paper_bgcolor='#FFFFFF',
            dragmode='pan',
            annotations=label_annotations
        )
        
        config = {
            'displayModeBar': True,
            'displaylogo': False,
            'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
            'modeBarButtonsToAdd': ['zoomIn2d', 'zoomOut2d', 'autoScale2d', 'resetScale2d'],
            'scrollZoom': True,
            'responsive': True
        }
        
        if save_path:
            if save_path.endswith('.html'):
                fig.write_html(save_path, config=config)
                print(f"网络图已保存到：{save_path}")
            else:
                try:
                    fig.write_image(save_path, width=1400, height=1000, scale=2)
                    print(f"网络图已保存到：{save_path}")
                except Exception as e:
                    html_path = save_path.replace('.png', '.html').replace('.jpg', '.html').replace('.pdf', '.html')
                    fig.write_html(html_path, config=config)
                    print(f"警告: 无法保存为静态图片（需要安装 kaleido: pip install kaleido）")
                    print(f"网络图已保存为HTML格式：{html_path}")
        
        if auto_open:
            fig.show(config=config)
        
        return fig
    
    def generate_network_plot(self, title: str = "商品关联网络图", 
                               figsize: Tuple[int, int] = (16, 12),
                               save_path: Optional[str] = None,
                               show_plot: bool = True,
                               min_lift_for_display: float = 1.2,
                               top_edges: Optional[int] = 50,
                               enable_hover: bool = True):
        return self.generate_interactive_plot(
            title=title,
            save_path=save_path,
            min_lift_for_display=min_lift_for_display,
            top_edges=top_edges,
            auto_open=show_plot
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
        report += "  - 提升度 > 3：极强关联\n"
        report += "  - 提升度 > 2：强关联\n"
        report += "  - 提升度 > 1.5：中等关联\n"
        
        if core_method == 'pagerank':
            report += "• 核心商品识别：PageRank算法\n"
            report += "  - 基于商品关联网络的链接结构\n"
            report += "  - 忽略零权重边，只考虑正关联\n"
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
        report += "高价值捆绑组合是指提升度最高的商品对，提升度越高表示关联越强。\n"
        report += "推荐策略按提升度分为三档：\n"
        report += "  • 极强关联（Lift > 3）：强烈推荐捆绑销售、设置组合优惠\n"
        report += "  • 强关联（Lift > 2）：推荐临近陈列、考虑组合套餐\n"
        report += "  • 中等关联（Lift > 1.5）：建议适度展示、观察趋势\n\n"
        
        def get_strategy_for_report(lift, product1, product2):
            if lift > 3:
                return f"【强烈推荐】将{product1}与{product2}进行捆绑销售，设置组合优惠价"
            elif lift > 2:
                return f"【推荐】将{product1}与{product2}临近陈列，考虑推出组合套餐"
            else:
                return f"【建议】在{product1}附近适度展示{product2}，观察销售趋势"
        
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
                report += f"     • 推荐策略：{get_strategy_for_report(lift, p1, p2)}\n\n"
        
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
        report += "  - 浅蓝色(#87CEEB)：弱关联\n"
        report += "• 交互功能：可拖拽平移、滚轮缩放、悬停查看详情\n\n"
        
        report += "五、建议行动\n"
        report += "-" * 40 + "\n"
        report += "1. 核心商品策略：\n"
        report += "   • 将Top核心商品作为促销活动的引流产品\n"
        report += "   • 在核心商品附近陈列其强关联商品\n"
        report += "   • 设计以核心商品为中心的套餐\n\n"
        
        report += "2. 捆绑销售策略（按提升度分级）：\n"
        report += "   • 极强关联（Lift > 3）：必须捆绑销售，设置组合优惠价\n"
        report += "   • 强关联（2 < Lift <= 3）：推荐临近陈列，考虑组合套餐\n"
        report += "   • 中等关联（1.5 < Lift <= 2）：适度展示，定期评估\n\n"
        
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
    df = generator.generate_receipts(num_receipts=2000)
    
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
    
    print("生成交互式网络图...")
    fig = visualizer.generate_interactive_plot(
        title="商品关联网络图（2000张小票数据分析）",
        save_path="product_network.html",
        min_lift_for_display=1.2,
        top_edges=60,
        auto_open=False
    )
    
    print("\n生成分析报告...")
    report = visualizer.generate_summary_report(
        output_path="analysis_report.txt",
        core_method=results.get("core_method", "pagerank")
    )
    print(report)
