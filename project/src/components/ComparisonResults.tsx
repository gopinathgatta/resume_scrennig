import { Trophy, Award, AlertCircle, Cpu, Zap, TrendingUp, TrendingDown, Minus, BrainCircuit } from 'lucide-react';

export interface DualResultItem {
  id: string;
  filename: string;
  /** Single matched role derived from the job description (shared across both models) */
  matchedRole: string;
  // BiLSTM
  bilstmScore: number;
  bilstmStatus: string;
  bilstmDecision: string;
  // BERT
  bertScore: number | null;
  bertStatus: string | null;
  bertDecision: string | null;
  // Ensemble
  ensembleScore: number | null;
  ensembleStatus: string | null;
  ensembleDecision: string | null;
}

interface ComparisonResultsProps {
  results: DualResultItem[];
}

const STATUS_COLORS: Record<string, string> = {
  'Highly Recommended': 'bg-emerald-100 text-emerald-800 border-emerald-300',
  'Recommended': 'bg-amber-100  text-amber-800  border-amber-300',
  'Not Recommended': 'bg-red-100    text-red-800    border-red-300',
};

const SCORE_BAR_COLOR = (score: number) => {
  if (score >= 80) return 'from-emerald-400 to-emerald-600';
  if (score >= 60) return 'from-amber-400  to-amber-600';
  return 'from-red-400    to-red-600';
};

const StatusIcon = ({ status }: { status: string }) => {
  if (status === 'Highly Recommended') return <Trophy className="h-4 w-4 text-emerald-600" />;
  if (status === 'Recommended') return <Award className="h-4 w-4 text-amber-600" />;
  return <AlertCircle className="h-4 w-4 text-red-600" />;
};

const WinnerBadge = ({ bilstmScore, bertScore, ensembleScore }: { bilstmScore: number; bertScore: number | null; ensembleScore: number | null }) => {
  if (ensembleScore !== null) {
      return (
        <span className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800 border border-emerald-300">
          <TrendingUp className="h-3 w-3" />
          Ensemble Final Score: {ensembleScore.toFixed(1)}%
        </span>
      );
  }
  
  if (bertScore === null) return null;
  const diff = Math.abs(bilstmScore - bertScore);

  if (diff < 1) {
    return (
      <span className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-bold bg-slate-100 text-slate-700 border border-slate-300">
        <Minus className="h-3 w-3" />
        Tied
      </span>
    );
  }
  if (bertScore > bilstmScore) {
    return (
      <span className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-bold bg-violet-100 text-violet-800 border border-violet-300">
        <TrendingUp className="h-3 w-3" />
        BERT leads by {diff.toFixed(1)}%
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-bold bg-blue-100 text-blue-800 border border-blue-300">
      <TrendingDown className="h-3 w-3" />
      BiLSTM leads by {diff.toFixed(1)}%
    </span>
  );
};

const ScorePanel = ({
  label,
  icon,
  iconColor,
  score,
  status,
  decision,
  accentGradient,
  headerBg,
}: {
  label: string;
  icon: React.ReactNode;
  iconColor: string;
  score: number | null;
  status: string | null;
  decision: string | null;
  accentGradient: string;
  headerBg: string;
}) => {
  if (score === null) {
    return (
      <div className="flex-1 rounded-2xl border border-slate-200 overflow-hidden bg-slate-50">
        <div className={`${headerBg} px-4 py-3 flex items-center gap-2`}>
          <span className={iconColor}>{icon}</span>
          <span className="font-semibold text-sm text-white">{label}</span>
        </div>
        <div className="p-4 text-center text-slate-400 text-sm italic">
          BERT engine unavailable — install torch &amp; transformers
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 rounded-2xl border border-slate-200 overflow-hidden bg-white shadow-sm hover:shadow-md transition-shadow">
      {/* Header */}
      <div className={`${headerBg} px-4 py-3 flex items-center gap-2`}>
        <span className={iconColor}>{icon}</span>
        <span className="font-semibold text-sm text-white">{label}</span>
      </div>

      <div className="p-5 space-y-4">
        {/* Big score number */}
        <div className="text-center">
          <p className="text-5xl font-black text-slate-800 leading-none">{score.toFixed(1)}</p>
          <p className="text-xs text-slate-400 mt-1 font-medium uppercase tracking-wide">Score / 100</p>
        </div>

        {/* Progress bar */}
        <div className="w-full bg-slate-100 rounded-full h-3 overflow-hidden">
          <div
            className={`h-full rounded-full bg-gradient-to-r ${SCORE_BAR_COLOR(score)} transition-all duration-700`}
            style={{ width: `${score}%` }}
          />
        </div>

        {/* Status badge */}
        {status && (
          <div className={`flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-full border text-xs font-semibold ${STATUS_COLORS[status] ?? STATUS_COLORS['Not Recommended']}`}>
            <StatusIcon status={status} />
            {status}
          </div>
        )}

        {/* Decision row */}
        {decision && (
          <div className="space-y-1.5 text-xs text-slate-600">
            <div className="flex justify-between">
              <span className="text-slate-400 font-medium">Decision</span>
              <span className="font-semibold text-slate-700">{decision}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export function ComparisonResults({ results }: ComparisonResultsProps) {
  if (results.length === 0) return null;

  const sortedResults = [...results].sort((a, b) => {
    // Sort by average score of both models
    const avgA = a.bertScore !== null ? (a.bilstmScore + a.bertScore) / 2 : a.bilstmScore;
    const avgB = b.bertScore !== null ? (b.bilstmScore + b.bertScore) / 2 : b.bilstmScore;
    return avgB - avgA;
  });

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-2xl font-bold text-slate-800">Model Comparison Results</h3>
          <p className="text-sm text-slate-500 mt-0.5">
            {results.length} resume{results.length !== 1 ? 's' : ''} analyzed — BiLSTM vs. BERT
          </p>
        </div>
      </div>

      {/* Per-resume comparison cards */}
      <div className="space-y-5">
        {sortedResults.map((result, index) => (
          <div
            key={result.id}
            className="bg-gradient-to-br from-slate-50 to-white border border-slate-200 rounded-2xl p-5 shadow-sm"
          >
            {/* Resume header row */}
            <div className="flex items-center justify-between mb-4 flex-wrap gap-3">
              <div className="flex items-center gap-3">
                <span className="inline-flex items-center justify-center w-8 h-8 rounded-full bg-gradient-to-br from-blue-500 to-indigo-600 text-white text-sm font-bold shadow">
                  {index + 1}
                </span>
                <div>
                  <p className="font-bold text-slate-800 text-sm">{result.filename}</p>
                  <p className="text-xs text-slate-400">Matched Role: <span className="font-semibold text-slate-700">{result.matchedRole}</span></p>
                </div>
              </div>
              <WinnerBadge bilstmScore={result.bilstmScore} bertScore={result.bertScore} ensembleScore={result.ensembleScore} />
            </div>

            {/* Side-by-side model panels */}
            <div className="flex gap-4 flex-col lg:flex-row">
              <ScorePanel
                label="BiLSTM Model"
                icon={<Zap className="h-4 w-4" />}
                iconColor="text-blue-100"
                score={result.bilstmScore}
                status={result.bilstmStatus}
                decision={result.bilstmDecision}
                accentGradient="from-blue-400 to-indigo-600"
                headerBg="bg-gradient-to-r from-blue-500 to-indigo-600"
              />
              <ScorePanel
                label="BERT Model (Fine-tuned)"
                icon={<Cpu className="h-4 w-4" />}
                iconColor="text-violet-100"
                score={result.bertScore}
                status={result.bertStatus}
                decision={result.bertDecision}
                accentGradient="from-violet-400 to-purple-600"
                headerBg="bg-gradient-to-r from-violet-500 to-purple-600"
              />
              <ScorePanel
                label="Ensemble AI (Late Fusion)"
                icon={<BrainCircuit className="h-4 w-4" />}
                iconColor="text-emerald-100"
                score={result.ensembleScore}
                status={result.ensembleStatus}
                decision={result.ensembleDecision}
                accentGradient="from-emerald-400 to-green-600"
                headerBg="bg-gradient-to-r from-emerald-500 to-green-600"
              />
            </div>
          </div>
        ))}
      </div>

      {/* Scoring legend */}
      <div className="bg-white border border-slate-200 rounded-2xl p-5">
        <h4 className="text-sm font-bold text-slate-700 mb-3">Scoring Guide</h4>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <div className="flex items-center gap-2 p-2 bg-emerald-50 rounded-lg border border-emerald-200">
            <div className="w-3 h-3 bg-emerald-500 rounded-full flex-shrink-0" />
            <span className="text-emerald-800"><strong>80–100%</strong> — Highly Recommended</span>
          </div>
          <div className="flex items-center gap-2 p-2 bg-amber-50 rounded-lg border border-amber-200">
            <div className="w-3 h-3 bg-amber-500 rounded-full flex-shrink-0" />
            <span className="text-amber-800"><strong>60–79%</strong> — Recommended</span>
          </div>
          <div className="flex items-center gap-2 p-2 bg-red-50 rounded-lg border border-red-200">
            <div className="w-3 h-3 bg-red-500 rounded-full flex-shrink-0" />
            <span className="text-red-800"><strong>Below 60%</strong> — Not Recommended</span>
          </div>
        </div>
      </div>
    </div>
  );
}
