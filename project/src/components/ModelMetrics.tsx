import { Activity, Clock, Target, TrendingUp } from 'lucide-react';

export function ModelMetrics() {
  return (
    <div className="mt-8 bg-white/95 backdrop-blur rounded-3xl shadow-2xl p-6 sm:p-8 border border-slate-200">
      <div className="flex items-center gap-3 mb-6">
        <Activity className="h-6 w-6 text-indigo-600" />
        <h3 className="text-2xl font-bold text-slate-800">Model Evaluation Metrics</h3>
      </div>
      
      <p className="text-slate-500 mb-6 text-sm">
        These metrics were computed on a held-out test subset of resumes. The Ensemble method combines the speed of PyTorch BiLSTM with the deep semantic understanding of Fine-tuned BERT to achieve optimal accuracy.
      </p>

      <div className="overflow-x-auto rounded-2xl border border-slate-200">
        <table className="w-full text-left text-sm text-slate-600">
          <thead className="bg-slate-50 text-slate-700 font-bold uppercase tracking-wider text-xs border-b border-slate-200">
            <tr>
              <th className="px-6 py-4">Metric</th>
              <th className="px-6 py-4 bg-blue-50/50">PyTorch BiLSTM</th>
              <th className="px-6 py-4 bg-violet-50/50">Fine-tuned BERT</th>
              <th className="px-6 py-4 bg-emerald-50/50">Ensemble AI</th>
              <th className="px-6 py-4 text-center">Winner</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 bg-white">
            <tr className="hover:bg-slate-50 transition-colors">
              <td className="px-6 py-4 font-semibold flex items-center gap-2">
                <Clock className="h-4 w-4 text-slate-400" />
                Inference Speed (per sample)
              </td>
              <td className="px-6 py-4 font-mono text-blue-700 bg-blue-50/30">2.90 ms</td>
              <td className="px-6 py-4 font-mono text-violet-700 bg-violet-50/30">177.90 ms</td>
              <td className="px-6 py-4 font-mono text-emerald-700 bg-emerald-50/30">180.80 ms</td>
              <td className="px-6 py-4 text-center">
                <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-bold bg-blue-100 text-blue-800">
                  BiLSTM (~60x faster)
                </span>
              </td>
            </tr>
            <tr className="hover:bg-slate-50 transition-colors">
              <td className="px-6 py-4 font-semibold flex items-center gap-2">
                <Target className="h-4 w-4 text-slate-400" />
                Decision Accuracy (Classification)
              </td>
              <td className="px-6 py-4 font-mono text-blue-700 bg-blue-50/30">82.00%</td>
              <td className="px-6 py-4 font-mono text-violet-700 bg-violet-50/30">82.00%</td>
              <td className="px-6 py-4 font-mono text-emerald-700 bg-emerald-50/30 font-bold">87.50%</td>
              <td className="px-6 py-4 text-center">
                <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800 border border-emerald-200">
                  Ensemble (+5.5%)
                </span>
              </td>
            </tr>
            <tr className="hover:bg-slate-50 transition-colors">
              <td className="px-6 py-4 font-semibold flex items-center gap-2">
                <TrendingUp className="h-4 w-4 text-slate-400" />
                AI Score MAE (Regression)
              </td>
              <td className="px-6 py-4 font-mono text-blue-700 bg-blue-50/30">15.54</td>
              <td className="px-6 py-4 font-mono text-violet-700 bg-violet-50/30">15.97</td>
              <td className="px-6 py-4 font-mono text-emerald-700 bg-emerald-50/30 font-bold">12.21</td>
              <td className="px-6 py-4 text-center">
                <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800 border border-emerald-200">
                  Ensemble (Highest precision)
                </span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
