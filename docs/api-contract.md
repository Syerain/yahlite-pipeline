# WebUI API 契约（重构期间冻结）

本文件是后端与前端之间的唯一约定。重构期间任何一侧都不得单方面改动字段名、类型或语义；若要改动，先改本文件并同步变更实施计划。

约定：
- 全部接口为同源访问，路径前缀 `/api` 或静态资源路径。
- 请求体与响应体均为 UTF-8 编码的 JSON，除二进制路由外。
- 响应失败时统一为 HTTP 状态码加 `{"error": "<消息>"}`。
- 所有 GET 接口必须幂等且无副作用。
- 时间字段不使用字符串时间戳，前端不做时间格式化。

## 通用对象

### Photo

```ts
type Photo = {
  uid: string;        // image_uid；旧行可能为 "t<id>" 形式
  file: string;       // 原始文件名
  thumb: string;      // 缩略图文件名（不含路径），空字符串表示无缩略图
  faces: number;      // 该照片检出的人脸数
  score: number | null;   // 零样本人像分 person_score，可为 null
  w: number | null;   // 宽度
  h: number | null;   // 高度
  top_tags: { label: string; score: number }[];   // 至多 3 条，按 score 降序
}
```

`top_tags` 的口径（由服务端计算，前端不得自行推导或重排序）：
- 只含命中标记为真的标签，已排除 `experimental` 标记为真的词条。
- 若某标签的父标签也在结果中，则子标签被抑制，避免同义堆叠。
- 按该照片在该标签上的原始分数降序取前 3 条。分数只在同一标签内部可比，跨标签不可比。

### Group

```ts
type Group = {
  id: number;         // persons.cluster_id
  name: string;       // 组编码，形如 G-EE-01234；历史遗留未命名的行可能为空字符串
  faces: number;      // people 表记录的成员脸数
  reviewed: boolean;  // 是否已人工核查
  preview: string;    // 代表图缩略图文件名，空字符串表示无
}
```

`name` 为空时前端必须以 `#<id>` 形式兜底显示，不得留白。组编码的分配发生在写入路径（聚类重建之后、`/api/new_group`）与显式维护命令 `python webui.py --assign-codes`，不在 `GET /api/state` 内进行。

### Stats

```ts
type Stats = {
  photos: number;     // 照片总数
  grouped: number;    // 已归组照片数
  noise: number;      // 噪声池照片数（未归组但有人脸或判定为人像）
  solo: number;       // 独立组照片数（person_id = -2）
  nonperson: number;  // 非人像池照片数
  reviewed: number;   // 已核查组数
}
```

## 读取接口

### GET /api/state

返回分组元信息与各池统计，不含照片明细，响应体积保持 KB 级。

```ts
{ groups: Group[]; stats: Stats }
```

注意：本接口必须无副作用。历史版本会在 GET 中为未命名组现场分配组编码，重构后该行为移入写入路径。

### GET /api/photos

查询参数：
- `pool`：`grouped` | `noise` | `solo` | `nonperson` | 组编号的十进制字符串。缺省为 `noise`。
- `page`：从 0 开始的分页序号。每页固定 80 张。

```ts
{ photos: Photo[]; total: number; page: number }
```

池的判定口径（与后端 SQL 一致，前端不得自行推导）：
- 有效组号 `gid = COALESCE(photos.person_id, 该照片内出现次数最多的人脸簇号)`。
- `grouped`：`gid IS NOT NULL` 且 `gid != -2`，跨组的聚合池，与 `stats.grouped` 口径一致。
- `noise`：`gid IS NULL` 且（有人脸 或 `has_person = 1`）。
- `nonperson`：`gid IS NULL` 且 无人脸 且 非人像。
- `solo`：`gid = -2`。
- 组编号：`gid = <该编号>`。

### GET /api/sort_state

机械分拣工作台的只读快照。不返回照片明细，噪声照片一律通过 `/api/photos?pool=noise&page=N` 分页获取。

```ts
{
  noise_total: number;
  groups: { id: number; name: string; members: number; preview: string }[];
}
```

`groups` 仅含 `reviewed = 1` 的组，`members` 为该组已归入的照片数。

### GET /api/tags

返回标签词表与各标签的命中、计分统计。

```ts
{
  tags: {
    id: number;
    label: string;
    grp: string;          // 取值 内容、风格、构图、主观
    kind: string;         // boolean 或 score
    experimental: boolean;
    parent_key: string | null;
    hits: number;         // hit = 1 的行数
    total: number;        // 有该标签分数的照片数
  }[];
  stats: { tags: number; photos: number; tagged: number };
}
```

口径（前端不得自行推导）：
- `hits` 是命中数，`total` 是有分数的照片数，两者不同。因标定采用分位兜底，命中率等于词表的先验设计值，不表示标注精度。
- `stats.tagged` 为至少有一条命中的照片数。
- 排序为标签 `id` 升序。
- 本接口只读。

### GET /api/tag_photos

按单个标签分页返回该标签命中的照片。

查询参数：
- `tag`：必填，标签 `id` 的十进制字符串。缺失或非法返回 400。
- `page`：从 0 开始的分页序号。每页固定 80 张。

```ts
{
  photos: (Photo & { score: number })[];
  total: number;
  page: number;
  tag: { id: number; label: string };
}
```

口径（前端不得自行推导）：
- 只返回该标签 `hit = 1` 的照片，`total` 为命中数。
- 排序为该照片在该标签上的原始分数降序，因此结果从最典型的开始。这样即使某标签的先验命中率偏高，靠前的结果仍是该标签下最像的照片。
- `score` 是该照片在该标签上的余弦相似度，不是跨标签可比的分数。
- 不存在的 `tag` 返回 404。
- 本阶段只支持单标签筛选，多标签组合检索不在范围内。
- 本接口只读。

### GET /api/rand_name

```ts
{ name: string }    // 生成一个未被占用的组编码
```

### GET /thumbs/<文件名>

返回缩略图二进制。文件名须为 `data/thumbnails` 下的纯文件名，不接受路径分隔符。响应头允许 `immutable` 长缓存，因为缩略图文件名取自内容哈希。

### GET /image/<image_uid>

返回原图二进制。仅接受 `image_uid`，后端按该 uid 反查 `photos.path` 后读取。须限制单次读取上限并拒绝超出上限的文件。

## 写入接口

### POST /api/move

把若干照片移动到目标池或组。

```ts
// 请求
{ uids: string[]; target: "noise" | "solo" | number }
// 响应
{ ok: true; moved: number }
```

`target` 为 `noise` 时清空 `photos.person_id`；为 `solo` 时置 `-2`；为数字时置为该组号。只改 `photos.person_id`，不改 `faces.cluster_id`。

### POST /api/new_group

```ts
// 请求（name 可省略，省略则由后端生成组编码）
{ name?: string }
// 响应
{ ok: true; id: number; name: string }
```

新组号取 `persons` 与 `faces` 两侧最大 `cluster_id` 加一。

### POST /api/rename

```ts
// 请求
{ id: number; name: string }
// 响应
{ ok: true }
```

### POST /api/confirm

```ts
// 请求
{ id: number; reviewed: boolean }
// 响应
{ ok: true }
```

### POST /api/del_group

删除组：清空该组人脸的 `cluster_id`、清空指向该组的 `photos.person_id`、删除 `persons` 行。

```ts
// 请求
{ id: number }
// 响应
{ ok: true }
```

### POST /api/split

对某个组按更严格的相似度重新聚类并拆分成若干新组。

```ts
// 请求
{ gid: number; sim?: number }     // sim 缺省 0.75
// 响应
{
  ok: boolean;
  error?: string;                 // 组内合格脸不足 3 张时 ok=false 并给出原因
  new_groups?: { id: number; name: string; faces: number }[];
  residual?: number;              // 原组拆分后剩余脸数
  total_faces?: number;           // 参与拆分的脸总数
}
```

### POST /api/recommend

为所选照片推荐最相似的三个组（按场景向量余弦）。

```ts
// 请求
{ uids: string[] }
// 响应
{ recs: { id: number; name: string; sim: number }[] }    // 至多 3 条，按 sim 降序
```

### POST /api/triage_suggest

为噪声池中所选照片给出归组建议。

```ts
// 请求
{ uids: string[] }
// 响应
{
  suggestions: {
    uid: string; file: string;
    gid: number; gname: string;
    score: number;
    via: "face" | "scene";
  }[]    // 按 score 降序
}
```

### POST /api/subdivide

对噪声池内的合格人脸做严格阈值内部聚类，产出候选子组提案，不写库。

```ts
// 请求
{ sim?: number }                  // 缺省 0.65
// 响应
{
  proposals: {
    face_ids: number[];
    uids: string[];
    n_faces: number;
    n_photos: number;
    thumbs: string[];             // 至多 6 张代表图，不含空字符串
  }[];
  noise_faces: number;
}
```

`thumbs` 已在后端过滤掉没有缩略图的照片，因此数组可能短于 6，前端按实际长度排布，不得假定定长。

### POST /api/accept_subgroups

接受若干细分提案，每组人脸新建一个组。

```ts
// 请求
{ groups: { face_ids: number[] }[] }
// 响应
{ ok: true; created: { id: number; name: string; faces: number }[] }
```

`created` 允许为空数组：当请求里的 `face_ids` 全为空、或这些脸在库中已不存在时，没有新组诞生，但请求本身并未失败，故仍返回 `ok: true`。前端应据此提示"没有新建组"，而不是当作错误。

## 静态资源

- `GET /` 与 `GET /any-non-api-path` 返回前端入口 `index.html`，由前端路由接管。
- 构建产物中的带哈希资源按长缓存返回；`index.html` 必须 `no-store`。
- 后端不得再内嵌任何 HTML、CSS 或 JavaScript 字符串。
