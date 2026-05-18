import { Card, CardBody, CardHeader, Divider, Grid, H1, H2, Pill, Row, Stack, Stat, Text, useHostTheme } from 'cursor/canvas';

function SectionCard({
  title,
  subtitle,
  tone,
  children,
}: {
  title: string;
  subtitle: string;
  tone?: 'default' | 'success' | 'warning' | 'danger' | 'info';
  children: React.ReactNode;
}) {
  return (
    <Card variant="outlined" size="md">
      <CardHeader
        title={title}
        subtitle={subtitle}
        trailing={<Pill tone={tone ?? 'default'} size="sm">模块</Pill>}
      />
      <CardBody>{children}</CardBody>
    </Card>
  );
}

function FlowStep({ step, title, desc, badge }: { step: string; title: string; desc: string; badge: string }) {
  return (
    <Row justify="space-between" align="center">
      <Stack gap={2}>
        <Text weight="semibold">{step} {title}</Text>
        <Text tone="secondary" size="small">{desc}</Text>
      </Stack>
      <Pill tone="default" size="sm">{badge}</Pill>
    </Row>
  );
}

export default function MedicalAiArchitectureCanvas() {
  const theme = useHostTheme();

  return (
    <Stack gap={20} style={{ color: theme.text.primary }}>
      <Stack gap={8}>
        <H1>前端页面结构图</H1>
        <Text tone="secondary">
          这是 `app_streamlit.py` 的页面结构总览。整体是“登录 / 主导航 / 影像分析 / 历史记录 / AI 咨询”的单页应用。
        </Text>
      </Stack>

      <Grid columns={4} gap={12}>
        <Stat value="5" label="页面层级" />
        <Stat value="3" label="主功能页" />
        <Stat value="2" label="身份页" />
        <Stat value="1" label="核心分析页" tone="info" />
      </Grid>

      <Divider />

      <Grid columns={2} gap={16}>
        <SectionCard title="应用入口" subtitle="最外层控制流" tone="info">
          <Stack gap={10}>
            <FlowStep step="1." title="初始化" desc="初始化数据库、session_state、模型加载标志" badge="init_app()" />
            <FlowStep step="2." title="加载模型" desc="启动时尝试加载 YOLO 检测模型" badge="load_yolo_model()" />
            <FlowStep step="3." title="路由页面" desc="未登录显示登录/注册，已登录进入主应用" badge="main()" />
          </Stack>
        </SectionCard>

        <SectionCard title="视觉风格" subtitle="页面观感与交互基调" tone="default">
          <Stack gap={10}>
            <Text>主色调偏蓝，整体像医疗后台系统。</Text>
            <Text>标题居中，登录区居中，结果区左右分栏。</Text>
            <Text>大量使用表格、提示框、折叠区和下载按钮，强调专业感。</Text>
          </Stack>
        </SectionCard>
      </Grid>

      <Divider />

      <H2>页面树</H2>
      <Grid columns={2} gap={16}>
        <SectionCard title="身份入口" subtitle="登录前的页面" tone="warning">
          <Stack gap={10}>
            <FlowStep step="A" title="登录页" desc="用户名 + 密码 + 登录按钮 + 去注册" badge="login_page()" />
            <FlowStep step="B" title="注册页" desc="用户名 + 邮箱 + 密码 + 确认密码 + 注册" badge="register_page()" />
          </Stack>
        </SectionCard>

        <SectionCard title="主应用" subtitle="登录后的三大功能区" tone="success">
          <Stack gap={10}>
            <FlowStep step="C1" title="影像分析" desc="上传、检测、标注、报告生成、下载" badge="analysis_page()" />
            <FlowStep step="C2" title="历史记录" desc="查看已保存病例、展开详情、下载历史报告" badge="history_page()" />
            <FlowStep step="C3" title="AI咨询" desc="聊天记录 + 简单问答 + 清空对话" badge="chat_page()" />
          </Stack>
        </SectionCard>
      </Grid>

      <Divider />

      <H2>核心页面结构</H2>
      <Grid columns={2} gap={16}>
        <Card variant="filled" size="lg">
          <CardHeader title="影像分析页布局" subtitle="左右两栏，右侧展示结果" />
          <CardBody>
            <Stack gap={12}>
              <Text weight="semibold">左栏：输入区</Text>
              <Stack gap={6}>
                <Text>• 批量上传胸片</Text>
                <Text>• 图片缩略图预览</Text>
                <Text>• VLM 开关与 GPU 状态</Text>
                <Text>• 患者信息表单</Text>
                <Text>• 开始批量 AI 分析按钮</Text>
              </Stack>
              <Divider />
              <Text weight="semibold">右栏：输出区</Text>
              <Stack gap={6}>
                <Text>• 检测数量 / 最高置信度</Text>
                <Text>• 标记后的影像</Text>
                <Text>• 分析报告展示</Text>
                <Text>• Markdown / JPG / TXT / PDF 下载</Text>
              </Stack>
            </Stack>
          </CardBody>
        </Card>

        <Card variant="outlined" size="lg">
          <CardHeader title="分析流程" subtitle="点击分析按钮后发生什么" />
          <CardBody>
            <Stack gap={10}>
              <FlowStep step="1" title="读取上传文件" desc="支持多张 JPG / PNG 影像" badge="upload" />
              <FlowStep step="2" title="图像预处理" desc="转换 RGB、转 BGR、送入检测模型" badge="preprocess" />
              <FlowStep step="3" title="YOLO 检测" desc="输出框、类别、置信度" badge="detect" />
              <FlowStep step="4" title="VLM/基础报告" desc="可选深度推理，失败则回退基础报告" badge="report" />
              <FlowStep step="5" title="保存记录" desc="写入数据库与历史记录" badge="save" />
              <FlowStep step="6" title="下载结果" desc="导出 Markdown、纯文本、图片、PDF" badge="export" />
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Divider />

      <Grid columns={3} gap={16}>
        <SectionCard title="历史记录页" subtitle="病例回看" tone="default">
          <Stack gap={8}>
            <Text>按用户查询历史分析记录。</Text>
            <Text>每条记录展示患者名、症状、年龄、日期。</Text>
            <Text>点击查看后展开完整报告与下载入口。</Text>
          </Stack>
        </SectionCard>

        <SectionCard title="AI咨询页" subtitle="轻量问答" tone="info">
          <Stack gap={8}>
            <Text>显示会话历史。</Text>
            <Text>输入问题后追加一轮用户/助手消息。</Text>
            <Text>支持清空对话。</Text>
          </Stack>
        </SectionCard>

        <SectionCard title="当前实现特点" subtitle="页面不是纯展示，而是产品闭环" tone="success">
          <Stack gap={8}>
            <Text>登录后才能访问核心功能。</Text>
            <Text>检测结果会影响报告生成。</Text>
            <Text>数据库把分析结果和聊天记录串起来。</Text>
          </Stack>
        </SectionCard>
      </Grid>

      <Divider />

      <Card variant="filled" size="lg">
        <CardHeader title="一眼看懂的页面关系" subtitle="从入口到输出的完整链路" />
        <CardBody>
          <Stack gap={10}>
            <Text>登录 / 注册 → 主导航 → 影像分析 / 历史记录 / AI咨询</Text>
            <Text>影像分析页是核心，负责“上传 → 检测 → 报告 → 下载”闭环。</Text>
            <Text>历史记录页负责沉淀；AI咨询页负责补充交互，但目前是轻量模板回复。</Text>
            <Text tone="secondary" size="small">如果你愿意，我下一步可以把这个页面继续细化成“组件拆分图”，直接对应每一块 UI 应该放在哪个子组件里。</Text>
          </Stack>
        </CardBody>
      </Card>
    </Stack>
  );
}
