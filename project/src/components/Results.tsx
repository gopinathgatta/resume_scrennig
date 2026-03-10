import { Trophy, Award, AlertCircle } from 'lucide-react';

export interface ResultItem {
  id: string;
  filename: string;
  aiScore: number;
  status: string;
  summary?: string;
}

interface ResultsProps {
  results: ResultItem[];
}

export function Results({ results }: ResultsProps) {
  if (results.length === 0) {
    return null;
  }

  const sortedResults = [...results].sort((a, b) => b.aiScore - a.aiScore);

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'Highly Recommended':
        return <Trophy className="h-5 w-5 text-green-600" />;
      case 'Recommended':
        return <Award className="h-5 w-5 text-yellow-600" />;
      default:
        return <AlertCircle className="h-5 w-5 text-red-600" />;
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'Highly Recommended':
        return 'bg-green-100 text-green-800 border-green-200';
      case 'Recommended':
        return 'bg-yellow-100 text-yellow-800 border-yellow-200';
      default:
        return 'bg-red-100 text-red-800 border-red-200';
    }
  };

  const getScoreColor = (score: number) => {
    if (score >= 80) return 'bg-green-500';
    if (score >= 60) return 'bg-yellow-500';
    return 'bg-red-500';
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-xl font-bold text-gray-800">
          Screening Results
        </h3>
        <span className="text-sm text-gray-500">
          {results.length} Resume{results.length !== 1 ? 's' : ''} Analyzed
        </span>
      </div>

      <div className="space-y-3">
        {sortedResults.map((result, index) => (
          <div
            key={result.id}
            className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm hover:shadow-md transition-shadow"
          >
            <div className="flex items-start justify-between gap-4">
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2 mb-2">
                  <span className="inline-flex items-center justify-center w-6 h-6 bg-gray-100 text-gray-700 text-xs font-semibold rounded-full">
                    {index + 1}
                  </span>
                  <h4 className="text-sm font-semibold text-gray-900 truncate">
                    {result.filename}
                  </h4>
                </div>

                <div className="flex items-center gap-3 flex-wrap">
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-gray-500">AI Score:</span>
                    <span className="text-lg font-bold text-gray-900">
                      {result.aiScore.toFixed(1)}%
                    </span>
                  </div>

                  <div className={`flex items-center gap-1 px-3 py-1 rounded-full border text-xs font-medium ${getStatusColor(result.status)}`}>
                    {getStatusIcon(result.status)}
                    <span>{result.status}</span>
                  </div>
                </div>

                <div className="mt-3">
                  <div className="w-full bg-gray-200 rounded-full h-2 overflow-hidden">
                    <div
                      className={`h-full ${getScoreColor(result.aiScore)} transition-all duration-500`}
                      style={{ width: `${result.aiScore}%` }}
                    />
                  </div>
                </div>

                {result.summary && (
                  <div className="mt-3 text-xs text-gray-600 bg-gray-50 p-2 rounded italic">
                    {result.summary}
                  </div>
                )}
              </div>
            </div>
          </div>
        ))}
      </div>

      <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 mt-6">
        <h4 className="text-sm font-semibold text-blue-900 mb-2">
          Scoring Guide
        </h4>
        <div className="space-y-1 text-xs text-blue-800">
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 bg-green-500 rounded-full" />
            <span><strong>80%+</strong> - Highly Recommended (Strong match)</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 bg-yellow-500 rounded-full" />
            <span><strong>60-79%</strong> - Recommended (Good match)</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 bg-red-500 rounded-full" />
            <span><strong>Below 60%</strong> - Not Recommended (Weak match)</span>
          </div>
        </div>
      </div>
    </div>
  );
}
