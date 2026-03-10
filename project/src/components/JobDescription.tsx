import { FileText } from 'lucide-react';

interface JobDescriptionProps {
  value: string;
  onChange: (value: string) => void;
}

export function JobDescription({ value, onChange }: JobDescriptionProps) {
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <FileText className="h-5 w-5 text-violet-400" />
        <h3 className="text-sm font-semibold text-slate-300">Paste Job Description</h3>
      </div>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={"Paste the job description here...\n\nExample:\nWe are looking for a Senior Software Engineer with 5+ years of experience in React, TypeScript, and Node.js. Strong problem-solving skills and experience with AWS are a plus."}
        className="w-full h-60 p-4 rounded-xl text-sm text-slate-200 placeholder-slate-500
          bg-slate-800/60 border border-white/10 focus:border-violet-500/60
          focus:ring-2 focus:ring-violet-500/20 focus:outline-none resize-none
          transition-all duration-200 leading-relaxed"
      />
      <p className="text-xs text-slate-500">
        Include required skills, qualifications, and responsibilities for best results.
      </p>
    </div>
  );
}
