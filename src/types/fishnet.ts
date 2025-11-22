export interface BoundingBox {
  yMin: number;
  xMin: number;
  yMax: number;
  xMax: number;
}

export interface FishAnalysis {
  species: {
    name: string;
    confidence: number;
  };
  freshness: {
    score: number;
    label: 'Fresh' | 'Stale';
  };
  disease: {
    name: string;
    hasDisease: boolean;
    confidence: number;
  };
  // ✅ Ensure this is here
  boundingBox?: BoundingBox; 
}