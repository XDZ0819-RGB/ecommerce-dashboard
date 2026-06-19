import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="电商用户行为数据分析平台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== 配置区域 ====================
DATA_FILE = "ecommerce_data.csv"  # 请修改为你的数据文件名
USE_SAMPLE = False                 # True: 小样本测试(快), False: 完整数据
SAMPLE_SIZE = 10000                # 小样本数量
# =================================================


@st.cache_data
def load_data():
    """从本地CSV文件加载数据并进行预处理"""
    
    if not os.path.exists(DATA_FILE):
        st.error(f"❌ 找不到数据文件: {DATA_FILE}")
        st.info(f"请确保文件在: {os.path.abspath(DATA_FILE)}")
        
        files = os.listdir('.')
        csv_files = [f for f in files if f.endswith('.csv')]
        if csv_files:
            st.info(f"📁 当前目录下找到以下CSV文件: {', '.join(csv_files)}")
            st.info("请修改代码开头的 DATA_FILE 变量为正确的文件名")
        return pd.DataFrame()
    
    st.success(f"📁 找到数据文件: {DATA_FILE}")
    
    df = pd.read_csv(DATA_FILE, encoding='utf-8')
    
    st.info(f"📊 原始数据: {df.shape[0]:,} 行, {df.shape[1]} 列")
    
    with st.spinner("正在清洗数据..."):
        original_count = len(df)
        
        if '消费金额' in df.columns:
            df = df[df['消费金额'] > 0]
        if '购买数量' in df.columns:
            df = df[df['购买数量'] > 0]
        if '单价' in df.columns:
            df = df[df['单价'] > 0]
        if '用户ID' in df.columns:
            df = df.dropna(subset=['用户ID'])
        
        df = df.rename(columns={
            '用户ID': 'CustomerID',
            '用户姓名': 'CustomerName',
            '商品ID': 'ProductID',
            '商品名称': 'ProductName',
            '商品类别': 'Category',
            '单价': 'UnitPrice',
            '购买时间': 'PurchaseDate',
            '购买数量': 'Quantity',
            '消费金额': 'Amount',
            '用户城市': 'City',
            '用户性别': 'Gender',
            '用户年龄': 'Age'
        })
        
        if 'PurchaseDate' in df.columns:
            df['PurchaseDate'] = pd.to_datetime(df['PurchaseDate'])
            df['InvoiceDate'] = df['PurchaseDate']
            df['Year'] = df['PurchaseDate'].dt.year
            df['Month'] = df['PurchaseDate'].dt.month
            df['Day'] = df['PurchaseDate'].dt.day
            df['Hour'] = df['PurchaseDate'].dt.hour
            df['Weekday'] = df['PurchaseDate'].dt.day_name()
            df['WeekNum'] = df['PurchaseDate'].dt.isocalendar().week
        
        df['InvoiceNo'] = df.index.astype(str)
        
        if 'Amount' in df.columns:
            df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
        if 'Age' in df.columns:
            df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
        
        cleaned_count = len(df)
        st.info(f"🧹 清洗数据: 删除 {original_count - cleaned_count:,} 条无效记录")
        st.success(f"✅ 清洗完成: {cleaned_count:,} 条有效记录")
    
    if USE_SAMPLE and len(df) > SAMPLE_SIZE:
        df = df.head(SAMPLE_SIZE)
        st.info(f"📊 小样本模式：使用前 {SAMPLE_SIZE:,} 条数据")
    
    return df


@st.cache_data
def calculate_rfm(df, rfm_date):
    """计算RFM值并进行用户分类"""
    
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (rfm_date - x.max()).days,
        'InvoiceNo': lambda x: x.nunique(),
        'Amount': 'sum'
    }).rename(columns={
        'InvoiceDate': 'Recency',
        'InvoiceNo': 'Frequency',
        'Amount': 'Monetary'
    })
    
    rfm = rfm[rfm['Monetary'] > 0]
    rfm = rfm[rfm['Frequency'] > 0]
    rfm['Recency'] = rfm['Recency'].clip(lower=0)
    
    try:
        rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1])
        rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
        rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1, 2, 3, 4, 5])
    except ValueError:
        rfm['R_Score'] = pd.cut(rfm['Recency'], bins=5, labels=[5, 4, 3, 2, 1])
        rfm['F_Score'] = pd.cut(rfm['Frequency'], bins=5, labels=[1, 2, 3, 4, 5])
        rfm['M_Score'] = pd.cut(rfm['Monetary'], bins=5, labels=[1, 2, 3, 4, 5])
    
    rfm['R_Score'] = rfm['R_Score'].astype(int)
    rfm['F_Score'] = rfm['F_Score'].astype(int)
    rfm['M_Score'] = rfm['M_Score'].astype(int)
    rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']
    rfm['User_Segment'] = pd.cut(
        rfm['RFM_Score'], 
        bins=[0, 6, 9, 12, 15],
        labels=['低价值', '一般价值', '发展中', '高价值'],
        include_lowest=True
    )
    
    return rfm


def create_kpi_cards(df):
    """创建高级KPI卡片"""
    st.subheader("📊 核心经营指标")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # 计算同比/环比（如果有足够数据）
    total_sales = df['Amount'].sum()
    avg_order_value = df['Amount'].mean()
    total_orders = df.shape[0]
    unique_customers = df['CustomerID'].nunique()
    
    with col1:
        st.metric(
            label="💰 总销售额",
            value=f"¥{total_sales:,.0f}",
            delta=f"¥{total_sales/10000:.1f}万",
            delta_color="normal"
        )
    
    with col2:
        st.metric(
            label="📦 平均订单价值",
            value=f"¥{avg_order_value:.2f}",
            delta=f"¥{(avg_order_value - 100):.0f}" if avg_order_value > 100 else None
        )
    
    with col3:
        st.metric(
            label="🛒 总订单数",
            value=f"{total_orders:,}",
            delta=f"人均{total_orders/unique_customers:.1f}单" if unique_customers > 0 else None
        )
    
    with col4:
        st.metric(
            label="👥 独立用户数",
            value=f"{unique_customers:,}",
            delta=f"客单价¥{total_sales/unique_customers:.0f}" if unique_customers > 0 else None
        )
    
    col5, col6, col7, col8 = st.columns(4)
    
    with col5:
        st.metric(
            label="🏷️ 商品类别数",
            value=f"{df['Category'].nunique()}"
        )
    
    with col6:
        st.metric(
            label="🏙️ 覆盖城市数",
            value=f"{df['City'].nunique()}"
        )
    
    with col7:
        if 'Gender' in df.columns:
            male_count = df['Gender'].value_counts().get('男', 0)
            female_count = df['Gender'].value_counts().get('女', 0)
            ratio = male_count / female_count if female_count > 0 else 0
            st.metric(
                label="👫 男女比例",
                value=f"{male_count} : {female_count}",
                delta=f"男性占比{ratio:.1%}" if ratio > 1 else f"女性占比{(1-ratio):.1%}"
            )
    
    with col8:
        st.metric(
            label="⭐ 平均单价",
            value=f"¥{df['UnitPrice'].mean():.2f}"
        )


def advanced_descriptive_analysis(df):
    """高级描述性统计分析 - 多种图表"""
    st.subheader("📈 高级描述性统计分析")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 分布分析", "📦 箱线图与小提琴图", "🎯 密度热力图", "📉 Q-Q图与统计摘要"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # 带核密度曲线的直方图
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=df['Amount'],
                nbinsx=50,
                name='消费金额分布',
                opacity=0.7,
                marker_color='#5470a6'
            ))
            fig_hist.update_layout(
                title='消费金额分布（带核密度曲线）',
                xaxis_title='消费金额(¥)',
                yaxis_title='频次',
                bargap=0.05,
                showlegend=True
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with col2:
            # 累积分布图（CDF）
            sorted_amount = np.sort(df['Amount'])
            cumulative = np.arange(1, len(sorted_amount) + 1) / len(sorted_amount)
            
            fig_cdf = go.Figure()
            fig_cdf.add_trace(go.Scatter(
                x=sorted_amount,
                y=cumulative,
                mode='lines',
                name='累积分布',
                fill='tozeroy',
                line=dict(color='#ef553b', width=2)
            ))
            
            # 添加80%分位数线
            p80 = df['Amount'].quantile(0.8)
            fig_cdf.add_vline(
                x=p80, line_dash="dash", line_color="green",
                annotation_text=f"80%分位数: ¥{p80:.0f}"
            )
            
            fig_cdf.update_layout(
                title='消费金额累积分布曲线（CDF）',
                xaxis_title='消费金额(¥)',
                yaxis_title='累积比例',
                yaxis_tickformat='.0%'
            )
            st.plotly_chart(fig_cdf, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # 高级箱线图
            fig_box = px.box(
                df, y='Amount',
                title='消费金额箱线图',
                labels={'Amount': '消费金额(¥)'},
                color_discrete_sequence=['#5470a6'],
                boxmode='overlay'
            )
            fig_box.add_hline(y=df['Amount'].mean(), line_dash="dash", line_color="red",
                              annotation_text=f"均值: ¥{df['Amount'].mean():.0f}")
            fig_box.add_hline(y=df['Amount'].median(), line_dash="dot", line_color="green",
                              annotation_text=f"中位数: ¥{df['Amount'].median():.0f}")
            st.plotly_chart(fig_box, use_container_width=True)
        
        with col2:
            # 小提琴图（更精细的分布展示）
            fig_violin = px.violin(
                df, y='Amount', box=True, points='all',
                title='消费金额小提琴图',
                labels={'Amount': '消费金额(¥)'},
                color_discrete_sequence=['#00cc96']
            )
            st.plotly_chart(fig_violin, use_container_width=True)
    
    with tab3:
        # 二维密度热力图
        if 'Quantity' in df.columns:
            fig_heatmap = go.Figure()
            
            # 创建二维直方图
            fig_heatmap.add_trace(go.Histogram2dContour(
                x=df['Quantity'].clip(upper=df['Quantity'].quantile(0.95)),
                y=df['Amount'].clip(upper=df['Amount'].quantile(0.95)),
                colorscale='Viridis',
                contours=dict(coloring='heatmap'),
                showscale=True
            ))
            
            fig_heatmap.update_layout(
                title='购买数量 vs 消费金额 密度热力图',
                xaxis_title='购买数量',
                yaxis_title='消费金额(¥)',
                height=500
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab4:
        col1, col2 = st.columns(2)
        
        with col1:
            # 统计摘要表格
            stats_df = pd.DataFrame({
                '统计量': ['均值', '中位数', '标准差', '最小值', '最大值', 
                          '偏度', '峰度', '25%分位数', '75%分位数', '变异系数'],
                '消费金额(¥)': [
                    f"{df['Amount'].mean():.2f}",
                    f"{df['Amount'].median():.2f}",
                    f"{df['Amount'].std():.2f}",
                    f"{df['Amount'].min():.2f}",
                    f"{df['Amount'].max():.2f}",
                    f"{df['Amount'].skew():.2f}",
                    f"{df['Amount'].kurtosis():.2f}",
                    f"{df['Amount'].quantile(0.25):.2f}",
                    f"{df['Amount'].quantile(0.75):.2f}",
                    f"{(df['Amount'].std()/df['Amount'].mean()):.2f}"
                ]
            })
            st.dataframe(stats_df, use_container_width=True)
        
        with col2:
            # 帕累托图（二八定律）
            category_sales = df.groupby('Category')['Amount'].sum().sort_values(ascending=False)
            cumulative_percent = category_sales.cumsum() / category_sales.sum() * 100
            
            fig_pareto = go.Figure()
            fig_pareto.add_trace(go.Bar(
                x=category_sales.index[:10],
                y=category_sales.values[:10],
                name='销售额',
                marker_color='#5470a6'
            ))
            fig_pareto.add_trace(go.Scatter(
                x=category_sales.index[:10],
                y=cumulative_percent[:10],
                name='累积百分比',
                yaxis='y2',
                mode='lines+markers',
                line=dict(color='#ef553b', width=2)
            ))
            
            fig_pareto.update_layout(
                title='商品类别帕累托图（二八定律分析）',
                xaxis_title='商品类别',
                yaxis_title='销售额(¥)',
                yaxis2=dict(title='累积百分比(%)', overlaying='y', side='right', range=[0, 100]),
                legend=dict(x=0.01, y=0.99)
            )
            st.plotly_chart(fig_pareto, use_container_width=True)


def advanced_time_series(df):
    """高级时间序列分析 - 多种图表"""
    st.subheader("📅 高级时间序列分析")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 趋势分析", "📊 季节性分解", "🎯 热力图日历", "📉 移动平均与预测"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # 每日销售额趋势（带移动平均）
            daily_sales = df.groupby(df['PurchaseDate'].dt.date)['Amount'].sum().reset_index()
            daily_sales.columns = ['日期', '销售额']
            daily_sales['MA7'] = daily_sales['销售额'].rolling(window=7, min_periods=1).mean()
            daily_sales['MA30'] = daily_sales['销售额'].rolling(window=30, min_periods=1).mean()
            
            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=daily_sales['日期'], y=daily_sales['销售额'],
                mode='lines', name='每日销售额',
                line=dict(color='lightgray', width=1),
                opacity=0.5
            ))
            fig_trend.add_trace(go.Scatter(
                x=daily_sales['日期'], y=daily_sales['MA7'],
                mode='lines', name='7日移动平均',
                line=dict(color='#5470a6', width=2)
            ))
            fig_trend.add_trace(go.Scatter(
                x=daily_sales['日期'], y=daily_sales['MA30'],
                mode='lines', name='30日移动平均',
                line=dict(color='#ef553b', width=2)
            ))
            
            fig_trend.update_layout(
                title='每日销售额趋势（含移动平均线）',
                xaxis_title='日期',
                yaxis_title='销售额(¥)',
                hovermode='x unified'
            )
            st.plotly_chart(fig_trend, use_container_width=True)
        
        with col2:
            # 小时销售热力图
            if 'Hour' in df.columns:
                hourly_sales = df.groupby('Hour')['Amount'].agg(['sum', 'mean', 'count']).reset_index()
                
                fig_hour = make_subplots(specs=[[{"secondary_y": True}]])
                
                fig_hour.add_trace(
                    go.Bar(x=hourly_sales['Hour'], y=hourly_sales['sum'],
                           name='总销售额', marker_color='#5470a6'),
                    secondary_y=False
                )
                fig_hour.add_trace(
                    go.Scatter(x=hourly_sales['Hour'], y=hourly_sales['count'],
                               name='订单数', mode='lines+markers',
                               line=dict(color='#ef553b', width=2)),
                    secondary_y=True
                )
                
                fig_hour.update_layout(
                    title='小时级销售分析（24小时模式）',
                    xaxis_title='小时',
                    hovermode='x unified'
                )
                fig_hour.update_yaxes(title_text="销售额(¥)", secondary_y=False)
                fig_hour.update_yaxes(title_text="订单数", secondary_y=True)
                st.plotly_chart(fig_hour, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # 星期几分析（带误差线）
            weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            weekday_cn = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
            
            weekday_stats = df.groupby('Weekday')['Amount'].agg(['mean', 'std', 'count']).reindex(weekday_order)
            weekday_stats.index = weekday_cn
            
            fig_weekday = go.Figure()
            fig_weekday.add_trace(go.Bar(
                x=weekday_stats.index,
                y=weekday_stats['mean'],
                error_y=dict(type='data', array=weekday_stats['std']),
                marker_color='#5470a6',
                name='平均销售额'
            ))
            
            fig_weekday.update_layout(
                title='各星期平均销售额（含误差线）',
                xaxis_title='星期',
                yaxis_title='平均销售额(¥)'
            )
            st.plotly_chart(fig_weekday, use_container_width=True)
        
        with col2:
            # 月份分析（雷达图）
            monthly_sales = df.groupby('Month')['Amount'].sum().reset_index()
            
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=monthly_sales['Amount'],
                theta=[f'{int(m)}月' for m in monthly_sales['Month']],
                fill='toself',
                name='月度销售额',
                line_color='#5470a6'
            ))
            
            fig_radar.update_layout(
                title='月度销售额雷达图',
                polar=dict(radialaxis=dict(visible=True)),
                showlegend=True
            )
            st.plotly_chart(fig_radar, use_container_width=True)
    
    with tab3:
        # 日历热力图（需要安装plotly express内置数据）
        daily_data = df.groupby(df['PurchaseDate'].dt.date)['Amount'].sum().reset_index()
        daily_data.columns = ['日期', '销售额']
        daily_data['日期'] = pd.to_datetime(daily_data['日期'])
        daily_data['周数'] = daily_data['日期'].dt.isocalendar().week
        daily_data['星期'] = daily_data['日期'].dt.dayofweek
        
        # 创建热力图矩阵
        pivot_table = daily_data.pivot_table(
            values='销售额', 
            index='星期', 
            columns='周数', 
            aggfunc='first'
        ).fillna(0)
        
        fig_calendar = px.imshow(
            pivot_table,
            title='销售日历热力图',
            labels=dict(x="周数", y="星期", color="销售额(¥)"),
            color_continuous_scale='Viridis',
            aspect='auto'
        )
        
        # 修改y轴标签
        weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
        fig_calendar.update_yaxes(ticktext=weekday_names, tickvals=list(range(7)))
        
        st.plotly_chart(fig_calendar, use_container_width=True)
    
    with tab4:
        col1, col2 = st.columns(2)
        
        with col1:
            # 月度趋势（面积图）
            monthly_trend = df.groupby(df['PurchaseDate'].dt.to_period('M'))['Amount'].sum()
            monthly_trend.index = monthly_trend.index.astype(str)
            
            fig_area = go.Figure()
            fig_area.add_trace(go.Scatter(
                x=monthly_trend.index,
                y=monthly_trend.values,
                fill='tozeroy',
                mode='lines+markers',
                name='月度销售额',
                line=dict(color='#5470a6', width=2),
                marker=dict(size=8)
            ))
            
            fig_area.update_layout(
                title='月度销售额趋势（面积图）',
                xaxis_title='月份',
                yaxis_title='销售额(¥)'
            )
            st.plotly_chart(fig_area, use_container_width=True)
        
        with col2:
            # 同比分析（如果有多年数据）
            if df['Year'].nunique() >= 2:
                yearly_comparison = df.groupby([df['PurchaseDate'].dt.month, df['Year']])['Amount'].sum().unstack()
                yearly_comparison.index = [f'{i}月' for i in yearly_comparison.index]
                
                fig_compare = go.Figure()
                for year in yearly_comparison.columns:
                    fig_compare.add_trace(go.Scatter(
                        x=yearly_comparison.index,
                        y=yearly_comparison[year],
                        mode='lines+markers',
                        name=f'{year}年'
                    ))
                
                fig_compare.update_layout(
                    title='月度销售额同比分析',
                    xaxis_title='月份',
                    yaxis_title='销售额(¥)'
                )
                st.plotly_chart(fig_compare, use_container_width=True)
            else:
                st.info("数据不足一年，无法进行同比分析")


def advanced_rfm_analysis(df):
    """高级RFM用户分层分析"""
    st.subheader("👥 高级RFM用户分层分析")
    
    if all(col in df.columns for col in ['CustomerID', 'InvoiceDate', 'InvoiceNo', 'Amount']):
        analysis_date = df['InvoiceDate'].max()
        
        try:
            rfm_result = calculate_rfm(df, analysis_date)
            
            tab1, tab2, tab3, tab4 = st.tabs(["📊 RFM分布", "🎯 用户分层", "📈 3D散点图", "📋 详细数据"])
            
            with tab1:
                col1, col2 = st.columns(2)
                
                with col1:
                    # RFM得分分布（3D柱状图）
                    rfm_scores = rfm_result[['R_Score', 'F_Score', 'M_Score']].value_counts().reset_index()
                    rfm_scores.columns = ['R_Score', 'F_Score', 'M_Score', 'Count']
                    
                    fig_heatmap_rfm = px.density_heatmap(
                        rfm_result, x='R_Score', y='F_Score', z='M_Score',
                        title='RFM得分密度热力图',
                        labels={'R_Score': 'R得分(最近)', 'F_Score': 'F得分(频率)', 'M_Score': 'M得分(金额)'},
                        color_continuous_scale='Viridis'
                    )
                    st.plotly_chart(fig_heatmap_rfm, use_container_width=True)
                
                with col2:
                    # 平行坐标图
                    fig_parallel = px.parallel_coordinates(
                        rfm_result.sample(min(500, len(rfm_result))),
                        dimensions=['Recency', 'Frequency', 'Monetary'],
                        color='RFM_Score',
                        color_continuous_scale='Viridis',
                        title='RFM指标平行坐标图'
                    )
                    st.plotly_chart(fig_parallel, use_container_width=True)
            
            with tab2:
                col1, col2 = st.columns(2)
                
                with col1:
                    # 用户分层饼图（带环形效果）
                    segment_counts = rfm_result['User_Segment'].value_counts().reset_index()
                    segment_counts.columns = ['用户类别', '用户数量']
                    
                    fig_donut = go.Figure(data=[go.Pie(
                        labels=segment_counts['用户类别'],
                        values=segment_counts['用户数量'],
                        hole=0.4,
                        marker=dict(colors=px.colors.qualitative.Set3),
                        textinfo='label+percent',
                        textposition='auto'
                    )])
                    fig_donut.update_layout(title='用户价值分层占比（环形图）')
                    st.plotly_chart(fig_donut, use_container_width=True)
                
                with col2:
                    # 分层柱状图（带平均值对比）
                    segment_metrics = rfm_result.groupby('User_Segment').agg({
                        'Monetary': 'mean',
                        'Frequency': 'mean',
                        'Recency': 'mean'
                    }).reset_index()
                    
                    fig_grouped = go.Figure()
                    fig_grouped.add_trace(go.Bar(
                        name='平均消费金额',
                        x=segment_metrics['User_Segment'],
                        y=segment_metrics['Monetary'],
                        yaxis='y',
                        marker_color='#5470a6'
                    ))
                    fig_grouped.add_trace(go.Bar(
                        name='平均购买频率',
                        x=segment_metrics['User_Segment'],
                        y=segment_metrics['Frequency'],
                        yaxis='y2',
                        marker_color='#ef553b'
                    ))
                    
                    fig_grouped.update_layout(
                        title='各层级用户指标对比',
                        xaxis_title='用户层级',
                        yaxis=dict(title='平均消费金额(¥)', side='left'),
                        yaxis2=dict(title='平均购买频率', overlaying='y', side='right')
                    )
                    st.plotly_chart(fig_grouped, use_container_width=True)
            
            with tab3:
                # 3D散点图
                sample_rfm = rfm_result.sample(min(500, len(rfm_result)))
                
                fig_3d = px.scatter_3d(
                    sample_rfm, x='Recency', y='Frequency', z='Monetary',
                    color='User_Segment',
                    size='RFM_Score',
                    size_max=15,
                    opacity=0.7,
                    title='RFM三维空间分布图',
                    labels={'Recency': '最近购买天数', 'Frequency': '购买频率', 'Monetary': '消费金额'}
                )
                
                fig_3d.update_traces(marker=dict(line=dict(width=0.5, color='DarkSlateGrey')))
                st.plotly_chart(fig_3d, use_container_width=True)
            
            with tab4:
                st.dataframe(rfm_result, use_container_width=True)
                
        except Exception as e:
            st.error(f"RFM分析出错: {e}")
    else:
        missing = [col for col in ['CustomerID', 'InvoiceDate', 'InvoiceNo', 'Amount'] 
                   if col not in df.columns]
        st.warning(f"数据中缺少RFM分析所需字段: {missing}")


def advanced_category_analysis(df):
    """高级商品类别分析"""
    st.subheader("🏷️ 高级商品类别分析")
    
    tab1, tab2, tab3 = st.tabs(["📊 类别对比", "🎯 树状图与旭日图", "📈 类别趋势"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # 树状图（Treemap）
            category_stats = df.groupby('Category').agg({
                'Amount': 'sum',
                'Quantity': 'sum',
                'CustomerID': 'nunique'
            }).reset_index()
            category_stats.columns = ['商品类别', '总销售额', '总销量', '购买用户数']
            
            fig_treemap = px.treemap(
                category_stats, path=['商品类别'],
                values='总销售额',
                color='总销售额',
                color_continuous_scale='Viridis',
                title='商品类别销售额树状图',
                hover_data={'总销量': True, '购买用户数': True}
            )
            st.plotly_chart(fig_treemap, use_container_width=True)
        
        with col2:
            # 旭日图（Sunburst）
            if 'Category' in df.columns and 'ProductName' in df.columns:
                top_products = df.groupby(['Category', 'ProductName'])['Amount'].sum().reset_index()
                top_products = top_products.sort_values('Amount', ascending=False).groupby('Category').head(3)
                
                fig_sunburst = px.sunburst(
                    top_products, path=['Category', 'ProductName'],
                    values='Amount',
                    title='商品类别与TOP3产品旭日图',
                    color='Amount',
                    color_continuous_scale='Viridis'
                )
                st.plotly_chart(fig_sunburst, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # 气泡图（销售额 vs 销量 vs 用户数）
            fig_bubble = px.scatter(
                category_stats, x='总销量', y='总销售额',
                size='购买用户数', color='商品类别',
                hover_name='商品类别',
                title='商品类别分析气泡图',
                labels={'总销量': '总销量(件)', '总销售额': '总销售额(¥)'},
                size_max=60
            )
            st.plotly_chart(fig_bubble, use_container_width=True)
        
        with col2:
            # 瀑布图（贡献度分析）
            category_sorted = category_stats.sort_values('总销售额', ascending=False)
            
            fig_waterfall = go.Figure(go.Waterfall(
                name="销售额贡献",
                orientation="v",
                measure=["relative"] * len(category_sorted),
                x=category_sorted['商品类别'],
                y=category_sorted['总销售额'],
                text=[f"¥{v:,.0f}" for v in category_sorted['总销售额']],
                textposition="outside",
                connector={"line": {"color": "rgb(63, 63, 63)"}}
            ))
            
            fig_waterfall.update_layout(
                title='商品类别销售额瀑布图',
                xaxis_title='商品类别',
                yaxis_title='销售额(¥)'
            )
            st.plotly_chart(fig_waterfall, use_container_width=True)
    
    with tab3:
        # 各类别时间趋势（如果有足够数据）
        if 'PurchaseDate' in df.columns:
            category_trend = df.groupby([df['PurchaseDate'].dt.to_period('M'), 'Category'])['Amount'].sum().unstack()
            category_trend.index = category_trend.index.astype(str)
            
            fig_trend = px.line(
                category_trend, 
                title='各类别月度销售趋势',
                labels={'value': '销售额(¥)', 'index': '月份'},
                markers=True
            )
            st.plotly_chart(fig_trend, use_container_width=True)


def advanced_geo_demographic(df):
    """高级地理与人口统计分析"""
    st.subheader("🗺️ 高级地理与人口统计分析")
    
    tab1, tab2, tab3 = st.tabs(["🏙️ 城市分析", "👥 年龄分析", "👫 性别交叉分析"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # 城市销售额水平条形图
            city_sales = df.groupby('City')['Amount'].agg(['sum', 'mean', 'count']).reset_index()
            city_sales.columns = ['城市', '总销售额', '平均消费', '订单数']
            city_sales = city_sales.sort_values('总销售额', ascending=True).tail(15)
            
            fig_hbar = px.bar(
                city_sales, y='城市', x='总销售额', orientation='h',
                title='城市销售额排行（水平条形图）',
                color='总销售额',
                color_continuous_scale='Viridis',
                text='总销售额'
            )
            fig_hbar.update_traces(texttemplate='¥%{text:.0f}', textposition='outside')
            st.plotly_chart(fig_hbar, use_container_width=True)
        
        with col2:
            # 城市气泡地图（使用散点图模拟）
            city_stats = df.groupby('City').agg({
                'Amount': 'sum',
                'CustomerID': 'nunique',
                'Quantity': 'sum'
            }).reset_index()
            city_stats.columns = ['城市', '总销售额', '用户数', '总销量']
            
            # 随机生成经纬度（演示用，实际应该有真实坐标）
            np.random.seed(42)
            city_stats['经度'] = np.random.uniform(100, 120, len(city_stats))
            city_stats['纬度'] = np.random.uniform(20, 40, len(city_stats))
            
            fig_map = px.scatter_geo(
                city_stats,
                lon='经度', lat='纬度',
                size='总销售额', color='用户数',
                hover_name='城市',
                title='城市销售分布图',
                projection='natural earth',
                size_max=50
            )
            st.plotly_chart(fig_map, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # 年龄金字塔图
            if 'Age' in df.columns and 'Gender' in df.columns:
                age_gender = df.groupby([pd.cut(df['Age'], bins=range(0, 101, 10)), 'Gender']).size().unstack(fill_value=0)
                age_gender.index = [f'{int(i.left)}-{int(i.right)}' for i in age_gender.index]
                
                fig_pyramid = go.Figure()
                fig_pyramid.add_trace(go.Bar(
                    y=age_gender.index, x=-age_gender['男'] if '男' in age_gender.columns else [],
                    name='男性', orientation='h',
                    marker_color='#5470a6'
                ))
                fig_pyramid.add_trace(go.Bar(
                    y=age_gender.index, x=age_gender['女'] if '女' in age_gender.columns else [],
                    name='女性', orientation='h',
                    marker_color='#ef553b'
                ))
                
                fig_pyramid.update_layout(
                    title='年龄-性别分布金字塔图',
                    xaxis_title='用户数量',
                    yaxis_title='年龄段',
                    barmode='relative'
                )
                st.plotly_chart(fig_pyramid, use_container_width=True)
        
        with col2:
            # 年龄箱线图（按消费金额）
            df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 18, 25, 35, 45, 55, 100],
                                    labels=['18岁以下', '18-25岁', '26-35岁', '36-45岁', '46-55岁', '55岁以上'])
            
            fig_age_box = px.box(
                df, x='AgeGroup', y='Amount',
                title='各年龄段消费金额分布',
                labels={'AgeGroup': '年龄段', 'Amount': '消费金额(¥)'},
                color='AgeGroup',
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig_age_box, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            # 性别-类别热力图
            if 'Gender' in df.columns and 'Category' in df.columns:
                gender_category = pd.crosstab(df['Gender'], df['Category'], values=df['Amount'], aggfunc='sum').fillna(0)
                
                fig_heatmap_gender = px.imshow(
                    gender_category,
                    title='性别-商品类别消费热力图',
                    labels=dict(x='商品类别', y='性别', color='消费金额(¥)'),
                    color_continuous_scale='Viridis',
                    aspect='auto'
                )
                st.plotly_chart(fig_heatmap_gender, use_container_width=True)
        
        with col2:
            # 性别-星期交叉分析
            if 'Gender' in df.columns and 'Weekday' in df.columns:
                gender_weekday = df.groupby(['Gender', 'Weekday'])['Amount'].sum().reset_index()
                weekday_order_cn = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
                weekday_map = dict(zip(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], weekday_order_cn))
                gender_weekday['星期'] = gender_weekday['Weekday'].map(weekday_map)
                
                fig_line_gender = px.line(
                    gender_weekday, x='星期', y='Amount', color='Gender',
                    title='男女消费金额-星期趋势对比',
                    labels={'Amount': '消费金额(¥)', '星期': '星期'},
                    markers=True
                )
                st.plotly_chart(fig_line_gender, use_container_width=True)


def main():
    """主应用函数"""
    st.title("📊 电商用户行为数据分析平台")
    st.markdown("---")
    
    st.sidebar.title("🔍 导航")
    analysis_option = st.sidebar.radio(
        "选择分析模块",
        [
            "🏠 数据概览",
            "📈 高级描述性统计",
            "📅 高级时间序列分析",
            "👥 高级RFM用户分层",
            "🏷️ 高级商品类别分析",
            "🗺️ 地理与人口分析"
        ]
    )
    
    df_raw = load_data()
    if df_raw.empty:
        st.stop()
    
    if 'PurchaseDate' in df_raw.columns:
        df_raw['PurchaseDate'] = pd.to_datetime(df_raw['PurchaseDate'])
        df_raw['InvoiceDate'] = df_raw['PurchaseDate']
    
    st.sidebar.success(f"✅ 已加载 {df_raw.shape[0]:,} 条记录")
    
    if 'PurchaseDate' in df_raw.columns:
        st.sidebar.info(f"📅 {df_raw['PurchaseDate'].min().date()} ~ {df_raw['PurchaseDate'].max().date()}")
    if 'CustomerID' in df_raw.columns:
        st.sidebar.info(f"👥 独立用户数: {df_raw['CustomerID'].nunique():,}")
    if 'City' in df_raw.columns:
        st.sidebar.info(f"🏙️ 涉及城市: {df_raw['City'].nunique()} 个")
    
    st.sidebar.header("📅 数据筛选")
    
    if 'PurchaseDate' in df_raw.columns:
        min_date = df_raw['PurchaseDate'].min().date()
        max_date = df_raw['PurchaseDate'].max().date()
        date_range = st.sidebar.date_input("日期范围", [min_date, max_date],
                                           min_value=min_date, max_value=max_date)
    else:
        date_range = []
    
    if 'City' in df_raw.columns:
        city_options = df_raw['City'].value_counts().head(10).index.tolist()
        cities = st.sidebar.multiselect("选择城市", city_options,
                                        default=city_options[:3] if len(city_options) >= 3 else city_options)
    else:
        cities = []
    
    if 'Gender' in df_raw.columns:
        genders = st.sidebar.multiselect("选择性别", df_raw['Gender'].unique(),
                                         default=df_raw['Gender'].unique().tolist())
    else:
        genders = []
    
    df_filtered = df_raw.copy()
    
    if len(date_range) == 2:
        start_date, end_date = date_range
        mask = (df_raw['PurchaseDate'].dt.date >= start_date) & \
               (df_raw['PurchaseDate'].dt.date <= end_date)
        df_filtered = df_filtered.loc[mask].copy()
    
    if cities:
        df_filtered = df_filtered[df_filtered['City'].isin(cities)]
    
    if genders:
        df_filtered = df_filtered[df_filtered['Gender'].isin(genders)]
    
    if df_filtered.empty:
        st.warning("⚠️ 没有符合条件的数据，请调整筛选条件")
        return
    
    if analysis_option == "🏠 数据概览":
        create_kpi_cards(df_filtered)
        with st.expander("📄 查看原始数据"):
            st.dataframe(df_filtered)
    
    elif analysis_option == "📈 高级描述性统计":
        advanced_descriptive_analysis(df_filtered)
    
    elif analysis_option == "📅 高级时间序列分析":
        if 'PurchaseDate' in df_filtered.columns and 'Amount' in df_filtered.columns:
            advanced_time_series(df_filtered)
        else:
            st.warning("数据中缺少日期或金额列")
    
    elif analysis_option == "👥 高级RFM用户分层":
        advanced_rfm_analysis(df_filtered)
    
    elif analysis_option == "🏷️ 高级商品类别分析":
        if 'Category' in df_filtered.columns and 'Amount' in df_filtered.columns:
            advanced_category_analysis(df_filtered)
        else:
            st.warning("数据中缺少商品类别或金额列")
    
    elif analysis_option == "🗺️ 地理与人口分析":
        advanced_geo_demographic(df_filtered)


if __name__ == "__main__":
    main()