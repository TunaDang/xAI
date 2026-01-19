import { useState, useEffect } from 'react'
import { conversationsApi, analysisApi, Conversation, Insight } from '../api/client'

export default function ConversationList() {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [selectedConversation, setSelectedConversation] = useState<Conversation | null>(null)
  const [insights, setInsights] = useState<Insight[]>([])
  const [loading, setLoading] = useState(true)
  const [page, setPage] = useState(0)
  const [total, setTotal] = useState(0)
  const [inboundOnly, setInboundOnly] = useState(true)
  const limit = 20

  useEffect(() => {
    loadConversations()
  }, [page, inboundOnly])

  const loadConversations = async () => {
    try {
      setLoading(true)
      const [convRes, countRes] = await Promise.all([
        conversationsApi.list({ skip: page * limit, limit, inbound_only: inboundOnly }),
        conversationsApi.count(inboundOnly),
      ])
      setConversations(convRes.data)
      setTotal(countRes.data.count)
    } catch (err) {
      console.error('Failed to load conversations', err)
    } finally {
      setLoading(false)
    }
  }

  const loadConversationInsights = async (conversation: Conversation) => {
    setSelectedConversation(conversation)
    try {
      const res = await analysisApi.listInsights({ limit: 10 })
      const filtered = res.data.filter(i => i.conversation_id === conversation.id)
      setInsights(filtered)
    } catch (err) {
      console.error('Failed to load insights', err)
    }
  }

  const totalPages = Math.ceil(total / limit)

  const getSentimentColor = (score: number | null) => {
    if (score === null) return 'text-gray-400'
    if (score > 0.33) return 'text-green-600'
    if (score < -0.33) return 'text-red-600'
    return 'text-yellow-600'
  }

  const getSentimentLabel = (score: number | null) => {
    if (score === null) return 'Not analyzed'
    if (score > 0.33) return 'Positive'
    if (score < -0.33) return 'Negative'
    return 'Neutral'
  }

  return (
    <div className="space-y-6">
      <div className="flex justify-between items-center">
        <h1 className="text-2xl font-bold text-gray-900">Conversations</h1>
        <div className="flex items-center space-x-4">
          <label className="flex items-center space-x-2">
            <input
              type="checkbox"
              checked={inboundOnly}
              onChange={(e) => {
                setInboundOnly(e.target.checked)
                setPage(0)
              }}
              className="rounded"
            />
            <span className="text-sm text-gray-600">Customer messages only</span>
          </label>
          <span className="text-sm text-gray-500">{total.toLocaleString()} conversations</span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Conversation list */}
        <div className="bg-white rounded-lg shadow">
          <div className="p-4 border-b">
            <h2 className="font-semibold text-gray-900">All Conversations</h2>
          </div>

          {loading ? (
            <div className="flex justify-center py-12">
              <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
            </div>
          ) : conversations.length > 0 ? (
            <>
              <div className="divide-y max-h-[600px] overflow-y-auto">
                {conversations.map((conv) => (
                  <div
                    key={conv.id}
                    onClick={() => loadConversationInsights(conv)}
                    className={`p-4 cursor-pointer hover:bg-gray-50 transition-colors ${
                      selectedConversation?.id === conv.id ? 'bg-blue-50' : ''
                    }`}
                  >
                    <div className="flex justify-between items-start mb-2">
                      <span className={`text-xs px-2 py-1 rounded-full ${
                        conv.inbound ? 'bg-blue-100 text-blue-800' : 'bg-gray-100 text-gray-800'
                      }`}>
                        {conv.inbound ? 'Customer' : 'Support'}
                      </span>
                      <span className="text-xs text-gray-500">
                        {new Date(conv.created_at).toLocaleDateString()}
                      </span>
                    </div>
                    <p className="text-sm text-gray-900 line-clamp-2">{conv.text}</p>
                    <div className="mt-2 text-xs text-gray-500">
                      Author: {conv.author_id}
                    </div>
                  </div>
                ))}
              </div>

              {/* Pagination */}
              <div className="p-4 border-t flex justify-between items-center">
                <button
                  onClick={() => setPage(Math.max(0, page - 1))}
                  disabled={page === 0}
                  className="px-3 py-1 border rounded text-sm disabled:opacity-50"
                >
                  Previous
                </button>
                <span className="text-sm text-gray-600">
                  Page {page + 1} of {totalPages}
                </span>
                <button
                  onClick={() => setPage(Math.min(totalPages - 1, page + 1))}
                  disabled={page >= totalPages - 1}
                  className="px-3 py-1 border rounded text-sm disabled:opacity-50"
                >
                  Next
                </button>
              </div>
            </>
          ) : (
            <div className="p-8 text-center text-gray-500">
              No conversations found. Ingest data from the dashboard.
            </div>
          )}
        </div>

        {/* Selected conversation detail */}
        <div className="bg-white rounded-lg shadow">
          <div className="p-4 border-b">
            <h2 className="font-semibold text-gray-900">Conversation Details</h2>
          </div>

          {selectedConversation ? (
            <div className="p-4 space-y-6">
              {/* Conversation text */}
              <div>
                <label className="block text-xs font-medium text-gray-500 mb-1">Tweet</label>
                <div className="p-4 bg-gray-50 rounded-lg">
                  <p className="text-gray-900">{selectedConversation.text}</p>
                </div>
              </div>

              {/* Metadata */}
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div>
                  <label className="block text-xs font-medium text-gray-500 mb-1">Tweet ID</label>
                  <div className="text-gray-900">{selectedConversation.tweet_id}</div>
                </div>
                <div>
                  <label className="block text-xs font-medium text-gray-500 mb-1">Author ID</label>
                  <div className="text-gray-900">{selectedConversation.author_id}</div>
                </div>
                <div>
                  <label className="block text-xs font-medium text-gray-500 mb-1">Type</label>
                  <div className="text-gray-900">{selectedConversation.inbound ? 'Customer' : 'Support'}</div>
                </div>
                <div>
                  <label className="block text-xs font-medium text-gray-500 mb-1">Created</label>
                  <div className="text-gray-900">
                    {new Date(selectedConversation.created_at).toLocaleString()}
                  </div>
                </div>
              </div>

              {/* Insights */}
              <div>
                <label className="block text-xs font-medium text-gray-500 mb-2">AI Insights</label>
                {insights.length > 0 ? (
                  <div className="space-y-4">
                    {insights.map((insight) => (
                      <div key={insight.id} className="p-4 border rounded-lg">
                        <div className="flex justify-between items-start mb-3">
                          <span className="text-xs bg-blue-100 text-blue-800 px-2 py-1 rounded">
                            {insight.model_used} / {insight.prompt_version}
                          </span>
                          <span className={`text-sm font-medium ${getSentimentColor(insight.sentiment_score)}`}>
                            {getSentimentLabel(insight.sentiment_score)}
                            {insight.sentiment_score !== null && ` (${insight.sentiment_score.toFixed(2)})`}
                          </span>
                        </div>

                        {insight.clusters && insight.clusters.length > 0 && (
                          <div className="mb-2">
                            <span className="text-xs text-gray-500">Clusters: </span>
                            <span className="text-sm text-gray-900">
                              {insight.clusters.join(', ')}
                            </span>
                          </div>
                        )}

                        {insight.knowledge_gaps && insight.knowledge_gaps.length > 0 && (
                          <div className="mb-2">
                            <span className="text-xs text-gray-500">Knowledge Gaps: </span>
                            <span className="text-sm text-orange-700">
                              {insight.knowledge_gaps.join(', ')}
                            </span>
                          </div>
                        )}

                        {insight.trends && insight.trends.length > 0 && (
                          <div className="mb-2">
                            <span className="text-xs text-gray-500">Trends: </span>
                            <span className="text-sm text-purple-700">
                              {insight.trends.join(', ')}
                            </span>
                          </div>
                        )}

                        {insight.reasoning && (
                          <div className="mt-3 text-xs text-gray-600 italic">
                            {insight.reasoning}
                          </div>
                        )}

                        <div className="mt-2 text-xs text-gray-400">
                          Confidence: {insight.confidence?.toFixed(2) || 'N/A'}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="p-4 bg-gray-50 rounded-lg text-gray-500 text-sm">
                    No insights available for this conversation. Run analysis from the dashboard.
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="p-8 text-center text-gray-500">
              Select a conversation to view details
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
