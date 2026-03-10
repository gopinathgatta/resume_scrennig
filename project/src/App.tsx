import { useState } from 'react';
import { Sparkles, Loader2, BrainCircuit } from 'lucide-react';
import { ResumeUpload } from './components/ResumeUpload';
import { JobDescription } from './components/JobDescription';
import { ComparisonResults, DualResultItem } from './components/ComparisonResults';
import { ModelMetrics } from './components/ModelMetrics';

interface ResumeFile {
  id: string;
  file: File;
  text: string;
}

function App() {
  const [resumes, setResumes] = useState<ResumeFile[]>([]);
  const [jobDescription, setJobDescription] = useState('');
  const [results, setResults] = useState<DualResultItem[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleAnalyze = async () => {
    if (resumes.length === 0) {
      setError('Please upload at least one resume');
      return;
    }
    if (!jobDescription.trim()) {
      setError('Please enter a job description');
      return;
    }

    setError(null);
    setIsProcessing(true);
    setResults([]);

    try {
      const newResults: DualResultItem[] = [];

      for (const resume of resumes) {
        const formData = new FormData();
        formData.append('resume_text', resume.text);
        formData.append('job_description', jobDescription);

        const response = await fetch('http://localhost:8000/score_compare', {
          method: 'POST',
          body: formData,
        });

        if (!response.ok) {
          const errorData = await response.json();
          throw new Error(errorData.detail || 'Failed to calculate scores');
        }

        const data = await response.json();

        newResults.push({
          id: resume.id,
          filename: resume.file.name,
          matchedRole: data.matched_role ?? 'Unknown',
          bilstmScore: data.bilstm_score,
          bilstmStatus: data.bilstm_status,
          bilstmDecision: data.bilstm_decision ?? 'Unknown',
          bertScore: data.bert_score,
          bertStatus: data.bert_status,
          bertDecision: data.bert_decision,
          // Add ensemble parameters 
          ensembleScore: data.ensemble_score ?? null,
          ensembleStatus: data.ensemble_status ?? null,
          ensembleDecision: data.ensemble_decision ?? null,
        });
      }

      setResults(newResults);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-indigo-950">
      {/* Animated background blobs */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-40 -left-40 w-96 h-96 bg-blue-600 rounded-full mix-blend-multiply filter blur-3xl opacity-20 animate-pulse" />
        <div className="absolute -bottom-40 -right-40 w-96 h-96 bg-violet-600 rounded-full mix-blend-multiply filter blur-3xl opacity-20 animate-pulse" style={{ animationDelay: '1s' }} />
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-96 h-96 bg-indigo-600 rounded-full mix-blend-multiply filter blur-3xl opacity-10 animate-pulse" style={{ animationDelay: '2s' }} />
      </div>

      <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
        {/* Header */}
        <header className="text-center mb-12">
          <div className="inline-flex items-center justify-center gap-3 mb-5">
            <div className="relative">
              <div className="absolute inset-0 bg-blue-500 rounded-xl blur opacity-60" />
              <div className="relative p-3 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-xl shadow-lg">
                <BrainCircuit className="h-8 w-8 text-white" />
              </div>
            </div>
            <h1 className="text-4xl sm:text-5xl font-black text-white tracking-tight">
              AI Resume Screener
            </h1>
          </div>
          <p className="text-slate-400 text-lg max-w-xl mx-auto">
            Compare resumes using <span className="text-blue-400 font-semibold">BiLSTM</span> and{' '}
            <span className="text-violet-400 font-semibold">BERT</span> models — side by side
          </p>

          {/* Model pills */}
          <div className="flex items-center justify-center gap-3 mt-5 flex-wrap">
            <span className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-blue-500/20 border border-blue-500/40 text-blue-300 text-xs font-semibold">
              <span className="w-2 h-2 bg-blue-400 rounded-full animate-pulse" />
              BiLSTM (PyTorch from scratch)
            </span>
            <span className="text-slate-600 font-light text-sm">vs</span>
            <span className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-violet-500/20 border border-violet-500/40 text-violet-300 text-xs font-semibold">
              <span className="w-2 h-2 bg-violet-400 rounded-full animate-pulse" style={{ animationDelay: '0.5s' }} />
              BERT (fine-tuned)
            </span>
          </div>
        </header>

        {/* Error banner */}
        {error && (
          <div className="mb-6 p-4 bg-red-500/10 border border-red-500/30 rounded-xl text-red-400 text-sm backdrop-blur">
            ⚠️ {error}
          </div>
        )}

        {/* Input grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
          <div className="bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-6 shadow-xl">
            <h2 className="text-sm font-bold text-slate-300 uppercase tracking-widest mb-4 flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-blue-400" />
              Upload Resumes
            </h2>
            <ResumeUpload onResumesChange={setResumes} />
          </div>

          <div className="bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-6 shadow-xl">
            <h2 className="text-sm font-bold text-slate-300 uppercase tracking-widest mb-4 flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-violet-400" />
              Job Description
            </h2>
            <JobDescription value={jobDescription} onChange={setJobDescription} />
          </div>
        </div>

        {/* Analyze button */}
        <div className="flex justify-center mb-10">
          <button
            onClick={handleAnalyze}
            disabled={isProcessing || resumes.length === 0 || !jobDescription.trim()}
            className="group relative px-10 py-4 rounded-2xl font-bold text-white text-lg shadow-2xl transition-all duration-200
              bg-gradient-to-r from-blue-600 to-violet-600 hover:from-blue-500 hover:to-violet-500
              disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:from-blue-600 disabled:hover:to-violet-600
              hover:scale-105 active:scale-95"
          >
            <span className="absolute inset-0 rounded-2xl bg-white opacity-0 group-hover:opacity-5 transition-opacity" />
            {isProcessing ? (
              <span className="flex items-center gap-3">
                <Loader2 className="h-5 w-5 animate-spin" />
                Analyzing with Both Models…
              </span>
            ) : (
              <span className="flex items-center gap-3">
                <BrainCircuit className="h-5 w-5" />
                Analyze &amp; Compare
              </span>
            )}
          </button>
        </div>

        {/* Results */}
        {results.length > 0 && (
          <div className="bg-white/95 backdrop-blur rounded-3xl shadow-2xl p-6 sm:p-8">
            <ComparisonResults results={results} />
          </div>
        )}

        {/* Evaluation Metrics */}
        <ModelMetrics />
      </div>
    </div>
  );
}

export default App;
