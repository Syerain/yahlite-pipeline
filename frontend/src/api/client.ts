import type {
  AcceptSubgroupsResponse,
  MoveResponse,
  MoveTarget,
  NewGroupResponse,
  OkResponse,
  PhotosResponse,
  Pool,
  RecommendResponse,
  SortStateResponse,
  SplitResponse,
  StateResponse,
  SubdivideResponse,
  TagPhotosResponse,
  TagsResponse,
  TriageSuggestResponse,
} from './types'

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

function errorMessageOf(body: unknown): string | null {
  if (typeof body !== 'object' || body === null) return null
  const raw = (body as { error?: unknown }).error
  return typeof raw === 'string' && raw.trim() !== '' ? raw : null
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, { cache: 'no-store', ...init })
  } catch {
    throw new ApiError('无法连接后端服务，请确认它在 127.0.0.1:8766 运行', 0)
  }

  if (!response.ok) {
    let fallback = `请求失败（HTTP ${response.status}）`
    try {
      const body: unknown = await response.json()
      fallback = errorMessageOf(body) ?? fallback
    } catch {
      // 错误体不是 JSON 时保留状态码文案
    }
    throw new ApiError(fallback, response.status)
  }

  try {
    return (await response.json()) as T
  } catch {
    throw new ApiError('响应不是合法的 JSON', response.status)
  }
}

function post<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export function errorText(error: unknown): string {
  if (error instanceof ApiError) return error.message
  if (error instanceof Error) return error.message
  return '未知错误'
}

export function fetchState(): Promise<StateResponse> {
  return request<StateResponse>('/api/state')
}

export function fetchPhotos(pool: Pool, page: number): Promise<PhotosResponse> {
  const query = new URLSearchParams({ pool: String(pool), page: String(page) })
  return request<PhotosResponse>(`/api/photos?${query.toString()}`)
}

export function fetchTags(): Promise<TagsResponse> {
  return request<TagsResponse>('/api/tags')
}

// 标签筛选结果每页同样 80 张，已由后端按 score 降序
export function fetchTagPhotos(tag: number, page: number): Promise<TagPhotosResponse> {
  const query = new URLSearchParams({ tag: String(tag), page: String(page) })
  return request<TagPhotosResponse>(`/api/tag_photos?${query.toString()}`)
}

export function movePhotos(uids: string[], target: MoveTarget): Promise<MoveResponse> {
  return post<MoveResponse>('/api/move', { uids, target })
}

export function fetchSortState(): Promise<SortStateResponse> {
  return request<SortStateResponse>('/api/sort_state')
}

export function triageSuggest(uids: string[]): Promise<TriageSuggestResponse> {
  return post<TriageSuggestResponse>('/api/triage_suggest', { uids })
}

export function subdivideNoise(sim: number): Promise<SubdivideResponse> {
  return post<SubdivideResponse>('/api/subdivide', { sim })
}

// 契约要求请求体为 {groups: [{face_ids}]}，这里按每个提案的人脸数组逐个包装
export function acceptSubgroups(faceIdGroups: number[][]): Promise<AcceptSubgroupsResponse> {
  return post<AcceptSubgroupsResponse>('/api/accept_subgroups', {
    groups: faceIdGroups.map((faceIds) => ({ face_ids: faceIds })),
  })
}

export function createGroup(): Promise<NewGroupResponse> {
  return post<NewGroupResponse>('/api/new_group', {})
}

export function renameGroup(id: number, name: string): Promise<OkResponse> {
  return post<OkResponse>('/api/rename', { id, name })
}

export function setGroupReviewed(id: number, reviewed: boolean): Promise<OkResponse> {
  return post<OkResponse>('/api/confirm', { id, reviewed })
}

export function deleteGroup(id: number): Promise<OkResponse> {
  return post<OkResponse>('/api/del_group', { id })
}

export function splitGroup(gid: number, sim: number): Promise<SplitResponse> {
  return post<SplitResponse>('/api/split', { gid, sim })
}

export function recommendGroups(uids: string[]): Promise<RecommendResponse> {
  return post<RecommendResponse>('/api/recommend', { uids })
}

export function thumbUrl(name: string): string {
  return `/thumbs/${encodeURIComponent(name)}`
}

export function imageUrl(uid: string): string {
  return `/image/${encodeURIComponent(uid)}`
}
