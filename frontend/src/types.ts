export type ChatMessage = {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  intent?: string;
  confidence?: number;
  source?: string;
  suggestions?: string[];
};

export type Stats = {
  conversations: number;
  feedback: number;
  average_rating: number;
  faq_entries: number;
  model?: {
    best_model?: string;
    accuracy?: number;
    macro_f1?: number;
  };
};

export type SpeechRecognitionConstructor = new () => SpeechRecognition;

export type SpeechRecognition = EventTarget & {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start: () => void;
  stop: () => void;
  onresult: ((event: SpeechRecognitionEvent) => void) | null;
  onend: (() => void) | null;
};

export type SpeechRecognitionEvent = {
  results: ArrayLike<{ 0: { transcript: string } }>;
};
