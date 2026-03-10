import { Upload, X, FileText } from 'lucide-react';
import { useState } from 'react';

interface ResumeFile {
  id: string;
  file: File;
  text: string;
}

interface ResumeUploadProps {
  onResumesChange: (resumes: ResumeFile[]) => void;
}

export function ResumeUpload({ onResumesChange }: ResumeUploadProps) {
  const [resumes, setResumes] = useState<ResumeFile[]>([]);
  const [isDragging, setIsDragging] = useState(false);

  const handleFileChange = async (files: FileList | null) => {
    if (!files) return;

    const newResumes: ResumeFile[] = [];

    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      if (
        file.type === 'application/pdf' ||
        file.type === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' ||
        file.type === 'text/plain'
      ) {
        const text = await extractText(file);

        const formData = new FormData();
        formData.append('file', file);
        try {
          await fetch('http://localhost:8000/upload', { method: 'POST', body: formData });
        } catch (error) {
          console.error('Failed to save resume locally:', error);
        }

        newResumes.push({
          id: Math.random().toString(36).substring(7),
          file,
          text,
        });
      }
    }

    const updatedResumes = [...resumes, ...newResumes];
    setResumes(updatedResumes);
    onResumesChange(updatedResumes);
  };

  const extractText = async (file: File): Promise<string> => {
    if (file.type === 'text/plain') return await file.text();
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = (e) => resolve((e.target?.result as string) || file.name);
      reader.readAsText(file);
    });
  };

  const removeResume = (id: string) => {
    const updated = resumes.filter((r) => r.id !== id);
    setResumes(updated);
    onResumesChange(updated);
  };

  return (
    <div className="space-y-4">
      {/* Drop zone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => { e.preventDefault(); setIsDragging(false); handleFileChange(e.dataTransfer.files); }}
        className={`relative border-2 border-dashed rounded-xl p-8 text-center transition-all duration-200 cursor-pointer
          ${isDragging
            ? 'border-blue-400 bg-blue-500/10 scale-[1.01]'
            : 'border-slate-600 hover:border-blue-500/50 hover:bg-white/5'
          }`}
      >
        <Upload className={`mx-auto h-10 w-10 mb-3 transition-colors ${isDragging ? 'text-blue-400' : 'text-slate-500'}`} />
        <p className="text-sm text-slate-300 mb-1">Drag &amp; drop resumes here</p>
        <p className="text-xs text-slate-500 mb-4">PDF, DOCX, or TXT</p>

        <input
          type="file"
          multiple
          accept=".pdf,.docx,.txt"
          onChange={(e) => handleFileChange(e.target.files)}
          className="hidden"
          id="resume-upload"
        />
        <label
          htmlFor="resume-upload"
          className="inline-block px-5 py-2 text-sm font-semibold rounded-lg cursor-pointer transition-all duration-200
            bg-gradient-to-r from-blue-600 to-blue-500 text-white hover:from-blue-500 hover:to-blue-400 shadow-md"
        >
          Browse Files
        </label>
      </div>

      {/* Uploaded file list */}
      {resumes.length > 0 && (
        <div className="space-y-2">
          <p className="text-xs font-semibold text-slate-400 uppercase tracking-wide">
            {resumes.length} file{resumes.length !== 1 ? 's' : ''} ready
          </p>
          {resumes.map((resume) => (
            <div
              key={resume.id}
              className="flex items-center justify-between px-3 py-2.5 bg-slate-700/40 border border-white/10 rounded-lg"
            >
              <div className="flex items-center gap-2 min-w-0">
                <FileText className="h-4 w-4 text-blue-400 flex-shrink-0" />
                <span className="text-sm text-slate-300 truncate">{resume.file.name}</span>
              </div>
              <button
                onClick={() => removeResume(resume.id)}
                className="ml-2 p-1 text-slate-500 hover:text-red-400 hover:bg-red-500/10 rounded transition-colors flex-shrink-0"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
