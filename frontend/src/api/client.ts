import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  headers: {
    'Content-Type': 'application/json',
  },
})

// Types
export interface Conversation {
  id: number
  tweet_id: string
  author_id: string
  inbound: boolean
  created_at: string
  text: string
  response_tweet_id: string | null
  in_response_to_tweet_id: string | null
  thread_id: string | null
}

export interface Insight {
  id: number
  conversation_id: number
  sentiment_score: number | null
  clusters: string[]
  knowledge_gaps: string[]
  trends: string[]
  confidence: number | null
  reasoning: string | null
  model_used: string
  prompt_version: string
  created_at: string
}

export interface EvaluationLabel {
  id: number
  conversation_id: number
  human_sentiment: number | null
  human_clusters: string[] | null
  human_knowledge_gaps: string[] | null
  human_trends: string[] | null
  test_split: string
  labeled_by: string | null
  notes: string | null
  created_at: string
  updated_at: string
}

export interface ConversationForLabeling {
  conversation: Conversation
  existing_label: EvaluationLabel | null
  latest_insight: Insight | null
}

export interface DashboardSummary {
  total_conversations: number
  analyzed_conversations: number
  avg_sentiment: number
  sentiment_distribution: {
    negative: number
    neutral: number
    positive: number
  }
  top_clusters: Array<{
    name: string
    count: number
    percentage: number
    avg_sentiment: number | null
  }>
  emerging_trends: Array<{
    name: string
    count: number
    first_seen: string
    last_seen: string
  }>
  knowledge_gaps: Array<{
    description: string
    count: number
  }>
  sentiment_over_time: Array<{
    date: string
    avg_sentiment: number
    count: number
  }>
}

export interface EvaluationRun {
  id: number
  name: string
  description: string | null
  model_used: string
  prompt_version: string
  test_split: string | null
  metrics: {
    sentiment_mae: number | null
    sentiment_balanced_accuracy: number | null
    sentiment_correlation: number | null
    clustering_ari: number | null
    clustering_vmeasure: number | null
    gaps_precision: number | null
    gaps_recall: number | null
    gaps_f1: number | null
    trends_precision_at_k: number | null
    llm_judge_avg_score: number | null
    llm_human_agreement: number | null
  }
  num_examples: number | null
  created_at: string
}

export interface AnalysisJob {
  id: number
  status: string
  total_conversations: number
  processed_conversations: number
  failed_conversations: number
  model_used: string
  prompt_version: string
  error_message: string | null
  started_at: string | null
  completed_at: string | null
  created_at: string
}

// API functions
export const conversationsApi = {
  list: (params?: { skip?: number; limit?: number; inbound_only?: boolean }) =>
    api.get<Conversation[]>('/conversations', { params }),

  get: (id: number) => api.get<Conversation>(`/conversations/${id}`),

  count: (inbound_only?: boolean) =>
    api.get<{ count: number }>('/conversations/count', { params: { inbound_only } }),

  ingest: (file_name: string, max_conversations: number) =>
    api.post('/conversations/ingest', null, { params: { file_name, max_conversations } }),
}

export const analysisApi = {
  getDashboard: (days?: number, model_used?: string, prompt_version?: string) =>
    api.get<DashboardSummary>('/analysis/dashboard', { params: { days, model_used, prompt_version } }),

  listInsights: (params?: { skip?: number; limit?: number; model_used?: string }) =>
    api.get<Insight[]>('/analysis/insights', { params }),

  createJob: (model_used: string, prompt_version: string, conversation_ids?: number[]) =>
    api.post<AnalysisJob>('/analysis/jobs', { model_used, prompt_version, conversation_ids }),

  listJobs: (params?: { skip?: number; limit?: number }) =>
    api.get<AnalysisJob[]>('/analysis/jobs', { params }),

  getJob: (id: number) => api.get<AnalysisJob>(`/analysis/jobs/${id}`),
}

export const evaluationApi = {
  getNextForLabeling: (test_split: string) =>
    api.get<ConversationForLabeling>('/evaluation/labeling/next', { params: { test_split } }),

  createLabel: (data: {
    conversation_id: number
    human_sentiment: number | null
    human_clusters: string[] | null
    human_knowledge_gaps: string[] | null
    human_trends: string[] | null
    test_split: string
    labeled_by: string | null
    notes: string | null
  }) => api.post<EvaluationLabel>('/evaluation/labels', data),

  getLabelingStats: () => api.get<Record<string, { labeled: number; partial: number; target: number }>>('/evaluation/labels/stats'),

  listRuns: (params?: { skip?: number; limit?: number }) =>
    api.get<EvaluationRun[]>('/evaluation/runs', { params }),

  createRun: (data: {
    name: string
    description?: string
    model_used: string
    prompt_version: string
    test_split?: string
  }) => api.post<EvaluationRun>('/evaluation/runs', data),

  getErrorBreakdown: (run_id: number) =>
    api.get(`/evaluation/runs/${run_id}/errors`),

  compareRuns: (run_ids: number[]) =>
    api.get('/evaluation/compare', { params: { run_ids } }),
}

export const modelsApi = {
  list: () => api.get<{
    models: Array<{ id: string; name: string; description: string }>
    prompt_versions: Array<{ id: string; name: string; description: string }>
  }>('/models'),
}

export default api
