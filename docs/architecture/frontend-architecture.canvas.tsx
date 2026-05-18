import {
  Card,
  CardBody,
  CardHeader,
  Divider,
  Grid,
  H1,
  H2,
  H3,
  Pill,
  Row,
  Stack,
  Stat,
  Text,
  useHostTheme,
  type CanvasTokens,
} from 'cursor/canvas';

function SectionCard({
  title,
  subtitle,
  children,
  tone,
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
  tone?: 'default' | 'info' | 'success' | 'warning';
}) {
  return (
    <Card variant="outlined">
      <CardHeader
        title={title}
        subtitle={subtitle}
        tone={tone}
      />
      <CardBody>{children}</CardBody>
    </Card>
  );
}

function Node({
  title,
  desc,
  badge,
  tone = 'default',
}: {
  title: string;
  desc: string;
  badge?: string;
  tone?: 'default' | 'info' | 'success' | 'warning';
}) {
  return (
    <Stack gap={8} style={{ padding: 12, border: '1px solid var(--canvas-border-subtle)', borderRadius: 8 }}>
      <Row align="center" justify="space-between">
        <H3>{title}</H3>
        {badge ? <Pill tone={tone === 'default' ? 'neutral' : tone}>{badge}</Pill> : null}
      </Row>
      <Text tone="secondary">{desc}</Text>
    </Stack>
  );
}

function Arrow() {
  return (
    <Row justify="center" style={{ padding: '4px 0' }}>
      <Text tone="secondary">↓</Text>
    </Row>
  );
}

export default function FrontendArchitectureCanvas() {
  const theme = useHostTheme();
  const tokens = theme.tokens as CanvasTokens;

  return (
    <Stack gap={20} style={{ padding: 20 }}>
      <Stack gap={8}>
        <H1>前端页面结构图</H1>
        <Text tone="secondary">
          这是一张对 `app_streamlit.py` 的页面结构与交互流向图，帮助快速理解登录、影像分析、历史记录和 AI 咨询的关系。
        </Text>
      </Stack>

      <Grid columns={4} gap={16}>
        <Stat value="4" label="主要页面层级" />
        <Stat value="3" label="侧边栏导航项" />
        <Stat value="2" label="核心数据流" />
        <Stat value="1" label="主入口文件" />
      </Grid>

      <Grid columns={2} gap={16}>
        <SectionCard title="页面总览" subtitle="从登录到三大功能页的切换关系">
          <Stack gap={12}>
            <Node title="应用入口" desc="启动 `app_streamlit.py` 后，先初始化数据库与 session state，再判断登录状态。" badge="Streamlit" tone="info" />
            <Arrow />
            <Node title="登录 / 注册页" desc="未登录时显示账号入口，登录成功后进入主应用。" badge="Auth" tone="warning" />
            <Arrow />
            <Node title="主应用页" desc="左侧侧边栏 + 右侧内容区，按导航切换分析、历史、咨询三页。" badge="Shell" tone="success" />
          </Stack>
        </SectionCard>

        <SectionCard title="视觉特点" subtitle="页面看起来是什么样">
          <Stack gap={10}>
            <Pill tone="info">医疗后台风</Pill>
            <Pill tone="neutral">蓝色主标题</Pill>
            <Pill tone="neutral">卡片式结果展示</Pill>
            <Pill tone="neutral">表格与折叠区并用</Pill>
            <Text tone="secondary">
              整体是一个专业、正式、偏临床工具型的工作台，不是娱乐型或营销型页面。
            </Text>
          </Stack>
        </SectionCard>
      </Grid>

      <Divider />

      <H2>主页面分区</H2>

      <Grid columns={3} gap={16}>
        <SectionCard title="左侧边栏" subtitle="全局导航与会话控制">
          <Stack gap={8}>
            <Text>显示当前用户名</Text>
            <Text>退出登录</Text>
            <Text>功能导航：影像分析 / 历史记录 / AI咨询</Text>
          </Stack>
        </SectionCard>

        <SectionCard title="右侧主内容区" subtitle="根据导航切换具体功能页">
          <Stack gap={8}>
            <Text>影像分析页：上传、检测、报告</Text>
            <Text>历史记录页：查询、查看、下载</Text>
            <Text>AI咨询页：对话、清空</Text>
          </Stack>
        </SectionCard>

        <SectionCard title="数据依赖" subtitle="页面背后的核心支撑">
          <Stack gap={8}>
            <Text>数据库：用户、记录、聊天</Text>
            <Text>YOLO：影像检测</Text>
            <Text>VLM：结构化报告</Text>
          </Stack>
        </SectionCard>
      </Grid>

      <Divider />

      <H2>影像分析页结构</H2>
      <Grid columns={2} gap={16}>
        <SectionCard title="左栏：输入区" subtitle="上传与患者信息填写">
          <Stack gap={10}>
            <Node title="批量上传" desc="支持多张 JPG / PNG 胸部影像上传，并生成缩略图预览。" badge="Upload" tone="info" />
            <Node title="VLM 开关" desc="可选择启用结构化报告、保持模型加载、查看 GPU 状态、释放显存。" badge="VLM" tone="warning" />
            <Node title="患者表单" desc="姓名、年龄、性别、症状、持续时间、病史等批量共用。" badge="Form" tone="success" />
            <Node title="开始分析" desc="触发 YOLO 检测；若开启 VLM，则进入深度分析链路。" badge="Run" tone="info" />
          </Stack>
        </SectionCard>

        <SectionCard title="右栏：结果区" subtitle="展示检测、报告与下载">
          <Stack gap={10}>
            <Node title="检测摘要" desc="显示病变数量与最高置信度。" badge="Metrics" tone="info" />
            <Node title="标注图像" desc="展示带框的影像结果。" badge="Image" tone="success" />
            <Node title="医学报告" desc="展示结构化文本报告和推理过程。" badge="Report" tone="warning" />
            <Node title="下载区" desc="支持 Markdown、TXT、JPG、PDF 四种导出方式。" badge="Export" tone="info" />
          </Stack>
        </SectionCard>
      </Grid>

      <Divider />

      <H2>页面流程图</H2>
      <Grid columns={5} gap={12}>
        <Card variant="outlined">
          <CardBody>
            <Stack gap={8}>
              <H3>登录</H3>
              <Text tone="secondary">用户名 / 密码</Text>
            </Stack>
          </CardBody>
        </Card>
        <Card variant="outlined">
          <CardBody>
            <Stack gap={8}>
              <H3>影像上传</H3>
              <Text tone="secondary">多图预览</Text>
            </Stack>
          </CardBody>
        </Card>
        <Card variant="outlined">
          <CardBody>
            <Stack gap={8}>
              <H3>YOLO 检测</H3>
              <Text tone="secondary">病灶定位</Text>
            </Stack>
          </CardBody>
        </Card>
        <Card variant="outlined">
          <CardBody>
            <Stack gap={8}>
              <H3>报告生成</H3>
              <Text tone="secondary">VLM 或基础报告</Text>
            </Stack>
          </CardBody>
        </Card>
        <Card variant="outlined">
          <CardBody>
            <Stack gap={8}>
              <H3>保存 / 下载</H3>
              <Text tone="secondary">历史记录与导出</Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Text size="small" tone="secondary">
        说明：图中的结构依据 `app_streamlit.py` 的实现整理，适合快速理解页面层级与交互路径。
      </Text>
    </Stack>
  );
}
