import { useState, useEffect, useRef, useCallback } from 'react';
import * as tf from '@tensorflow/tfjs';

// 1. Global Definition
declare global {
  interface Window {
    tflite: any;
    tf: any;
  }
}

export interface AnalysisResult {
  species: { name: string; confidence: number; };
  freshness: { score: number; label: 'Fresh' | 'Stale'; };
  disease: { name: string; confidence: number; };
  boundingBox?: { xMin: number; yMin: number; xMax: number; yMax: number; };
}

export const useFishNet = () => {
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [modelError, setModelError] = useState<string | null>(null);
  
  const modelsRef = useRef<any>({ yolo: null, hydra: null });
  const labelsRef = useRef<{ species: string[]; disease: string[]; }>({ species: [], disease: [] });

  // --- INITIALIZATION ---
  useEffect(() => {
    const loadResources = async () => {
      try {
        setIsModelLoading(true);
        console.log("hz: 🔄 Initializing Offline AI...");

        // A. Wait for Scripts
        let retries = 0;
        while ((!window.tflite || !window.tf) && retries < 50) {
            await new Promise(r => setTimeout(r, 100));
            retries++;
        }
        
        if (!window.tflite) throw new Error("Local TFLite failed to load.");
        
        const tflite = window.tflite;
        tflite.setWasmPath('/tflite/'); // Local WASM path

        // B. Load Models (Nuclear Version)
        const [yolo, hydra] = await Promise.all([
          tflite.loadTFLiteModel('/models/fish_detector_v1.tflite'),
          tflite.loadTFLiteModel('/models/fishnet_final_v4_nuclear.tflite') 
        ]);

        // C. Load Labels (Hardcoded Fallback if fetch fails)
        try {
            const speciesText = await fetch('/models/labels_species.txt').then(r => r.text());
            const diseaseText = await fetch('/models/labels_disease.txt').then(r => r.text());
            labelsRef.current.species = speciesText.split('\n').map(s => s.trim()).filter(s => s);
            labelsRef.current.disease = diseaseText.split('\n').map(s => s.trim()).filter(s => s);
        } catch (e) {
            console.error("hz: Label fetch failed, using defaults");
            // Fallback so app doesn't crash
            labelsRef.current.species = ['barramundi', 'catfish', 'catla', 'crab', 'healthy', 'mackerel', 'mrigal', 'prawn', 'red_mullet', 'rohu', 'sardine', 'sea_bream', 'tilapia', 'trout', 'wild_fish_background'];
            labelsRef.current.disease = ['black_gill_disease', 'healthy', 'white_spot_virus'];
        }

        modelsRef.current = { yolo, hydra };
        console.log("hz: ✅ System Online. Species Count:", labelsRef.current.species.length);
        setIsModelLoading(false);

      } catch (err: any) {
        console.error("hz: ❌ Init Failed:", err);
        setModelError(`Offline Load Error: ${err.message}`);
        setIsModelLoading(false);
      }
    };

    loadResources();
  }, []);

  // --- INFERENCE ---
  const analyzeFish = useCallback(async (imageElement: HTMLImageElement): Promise<AnalysisResult | null> => {
    if (!modelsRef.current.yolo || !modelsRef.current.hydra) {
        console.warn("hz: Models not ready.");
        return null;
    }
    
    const tf = window.tf; 

    try {
      // A. PREPROCESS
      const inputTensor = tf.tidy(() => {
        return tf.browser.fromPixels(imageElement)
          .resizeBilinear([224, 224])
          .expandDims(0)
          .div(255.0);
      });

      // B. HYDRA PREDICTION
      const hydraResult = modelsRef.current.hydra.predict(inputTensor);
      
      // C. DECODE
      let speciesTensor, freshnessTensor, diseaseTensor;
      const results = Array.isArray(hydraResult) ? hydraResult : Object.values(hydraResult);
      
      // Find by shape
      speciesTensor = results.find((t: any) => t.shape[1] === labelsRef.current.species.length);
      diseaseTensor = results.find((t: any) => t.shape[1] === labelsRef.current.disease.length);
      freshnessTensor = results.find((t: any) => t.shape[1] === 1);

      if (!speciesTensor || !diseaseTensor) {
          // Fallback mapping if shapes mismatch (Safety Net)
          console.warn("hz: Shape mismatch, attempting fallback map...");
          speciesTensor = results[0]; // Assume standard order
          freshnessTensor = results[1];
          diseaseTensor = results[2];
      }

      const speciesData = await speciesTensor.data();
      const diseaseData = await diseaseTensor.data();
      const freshnessData = await freshnessTensor.data();

      // --- SMART FILTERING (5% Threshold) ---
      const bgIndex = labelsRef.current.species.indexOf("wild_fish_background");
      const healthyLabelIndex = labelsRef.current.species.indexOf("healthy");
      
      let bestFishIdx = -1;
      let bestFishConf = 0;

      for (let i = 0; i < speciesData.length; i++) {
          if (i === bgIndex || i === healthyLabelIndex) continue;
          if (speciesData[i] > bestFishConf) {
              bestFishConf = speciesData[i];
              bestFishIdx = i;
          }
      }

      // The 5% Rescue Logic
      let finalSpeciesIdx = -1;
      if (bestFishConf > 0.05) { // 5% Threshold
          finalSpeciesIdx = bestFishIdx;
      } else {
          finalSpeciesIdx = speciesData.indexOf(Math.max(...speciesData));
      }

      const diseaseIdx = diseaseData.indexOf(Math.max(...diseaseData));
      const freshnessScore = freshnessData[0];

      // CLEANUP
      inputTensor.dispose();
      if (hydraResult.dispose) hydraResult.dispose();
      results.forEach((t: any) => t.dispose());

      return {
        species: { 
            name: labelsRef.current.species[finalSpeciesIdx], 
            confidence: speciesData[finalSpeciesIdx] * 100 
        },
        freshness: { 
            score: freshnessScore, 
            label: freshnessScore > 0.5 ? 'Fresh' : 'Stale' 
        },
        disease: { 
            name: labelsRef.current.disease[diseaseIdx], 
            confidence: diseaseData[diseaseIdx] * 100 
        },
        boundingBox: { xMin: 0.1, yMin: 0.1, xMax: 0.9, yMax: 0.9 } 
      };

    } catch (err) {
      console.error("hz: ❌ Inference Error:", err);
      // Return NULL so UI handles it gracefully
      return null;
    }
  }, []);

  return { analyzeFish, isModelLoading, modelError };
};