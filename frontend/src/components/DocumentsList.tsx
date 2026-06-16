/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useMemo } from "react";
import { 
  Search, 
  Eye, 
  Trash2, 
  Download, 
  ChevronLeft, 
  ChevronRight, 
  Sparkles,
  FileSpreadsheet,
  FileText,
  BadgeAlert,
} from "lucide-react";
import { DocumentData, SearchResult } from "../types.js";
import { searchDocuments } from "../services/api.js";

interface DocumentsListProps {
  documents: DocumentData[];
  onViewDoc: (id: string) => void;
  onDeleteDoc: (id: string) => void;
}

export default function DocumentsList({ 
  documents, 
  onViewDoc, 
  onDeleteDoc 
}: DocumentsListProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("Tous");
  const [selectedStatus, setSelectedStatus] = useState("Tous");
  const [currentPage, setCurrentPage] = useState(1);
  const itemsPerPage = 8;

  // Semantic search state
  const [semanticQuery, setSemanticQuery] = useState("");
  const [semanticResults, setSemanticResults] = useState<SearchResult[] | null>(null);
  const [semanticLoading, setSemanticLoading] = useState(false);
  const [semanticError, setSemanticError] = useState<string | null>(null);
  const semanticDebounceRef = React.useRef<ReturnType<typeof setTimeout> | null>(null);

  // Derive active system categories from documents to populate dynamic filters
  const availableCategories = useMemo(() => {
    const cats = new Set<string>();
    documents.forEach(d => {
      if (d.category) cats.add(d.category);
    });
    return Array.from(cats);
  }, [documents]);

  // Filter & Search logic
  const filteredDocuments = useMemo(() => {
    return documents.filter((doc) => {
      const matchSearch = doc.name.toLowerCase().includes(searchQuery.toLowerCase()) || 
                          doc.extractedText.toLowerCase().includes(searchQuery.toLowerCase()) ||
                          doc.summary.toLowerCase().includes(searchQuery.toLowerCase());
      
      const matchCategory = selectedCategory === "Tous" || doc.category === selectedCategory;
      const matchStatus = selectedStatus === "Tous" || doc.status === selectedStatus;

      return matchSearch && matchCategory && matchStatus;
    });
  }, [documents, searchQuery, selectedCategory, selectedStatus]);

  // Pagination logic
  const totalItems = filteredDocuments.length;
  const totalPages = Math.ceil(totalItems / itemsPerPage) || 1;
  const paginatedDocs = useMemo(() => {
    const startIdx = (currentPage - 1) * itemsPerPage;
    return filteredDocuments.slice(startIdx, startIdx + itemsPerPage);
  }, [filteredDocuments, currentPage]);

  const handlePageChange = (direction: "prev" | "next") => {
    if (direction === "prev" && currentPage > 1) {
      setCurrentPage(prev => prev - 1);
    } else if (direction === "next" && currentPage < totalPages) {
      setCurrentPage(prev => prev + 1);
    }
  };

  // Semantic search handler with 400 ms debounce
  const handleSemanticInput = (value: string) => {
    setSemanticQuery(value);
    if (semanticDebounceRef.current) clearTimeout(semanticDebounceRef.current);
    if (!value.trim()) {
      setSemanticResults(null);
      setSemanticError(null);
      return;
    }
    semanticDebounceRef.current = setTimeout(async () => {
      setSemanticLoading(true);
      setSemanticError(null);
      try {
        const results = await searchDocuments(value.trim(), 10);
        setSemanticResults(results);
      } catch (e: any) {
        setSemanticError(e.message || "Erreur de recherche");
        setSemanticResults([]);
      } finally {
        setSemanticLoading(false);
      }
    }, 400);
  };

  const clearSemanticSearch = () => {
    setSemanticQuery("");
    setSemanticResults(null);
    setSemanticError(null);
    if (semanticDebounceRef.current) clearTimeout(semanticDebounceRef.current);
  };

  // Safe file downloader helper
  const handleDownloadStub = (docName: string, text: string) => {
    const element = document.createElement("a");
    const file = new Blob([text], {type: 'text/plain'});
    element.href = URL.createObjectURL(file);
    element.download = docName.replace(/\.[^/.]+$/, "") + "_extracted.txt";
    document.body.appendChild(element);
    element.click();
    document.body.removeChild(element);
  };

  return (
    <div className="p-4 md:p-8 space-y-8 max-w-7xl mx-auto" id="documents-list-container">
      {/* Page Title */}
      <div className="space-y-1">
        <h1 className="text-3xl font-bold tracking-tight text-[#131b2e] font-sans">
          Documents Enterprise
        </h1>
        <p className="text-sm text-[#464555]">
          Recherchez, filtrez, exportez, et gérez vos documents d'entreprise analysés par Intelligence Artificielle.
        </p>
      </div>

      {/* Semantic Search Bar */}
      <div className="bg-[#3525cd]/5 border border-[#3525cd]/20 rounded-2xl p-4 flex items-center gap-3">
        <div className="relative flex-1">
          <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 text-[#3525cd] shrink-0" size={16} />
          <input
            type="text"
            value={semanticQuery}
            onChange={(e) => handleSemanticInput(e.target.value)}
            placeholder="Recherche sémantique (ChromaDB)… ex: note de service ministère"
            className="w-full bg-white border border-[#3525cd]/30 rounded-xl pl-9 pr-4 py-2.5 text-sm outline-none focus:ring-2 focus:ring-[#3525cd]/20 focus:border-[#3525cd] text-[#131b2e] placeholder:text-slate-400"
          />
          {semanticLoading && (
            <span className="absolute right-3 top-1/2 -translate-y-1/2 h-4 w-4 border-2 border-[#3525cd] border-t-transparent rounded-full animate-spin" />
          )}
        </div>
        {semanticQuery && (
          <button
            onClick={clearSemanticSearch}
            className="text-xs font-bold text-[#3525cd] hover:underline px-3 py-2 rounded-lg hover:bg-[#3525cd]/10 transition-colors whitespace-nowrap"
          >
            Effacer
          </button>
        )}
        <span className="text-[10px] font-bold text-[#3525cd] bg-[#3525cd]/10 px-2 py-1 rounded-full uppercase tracking-wider whitespace-nowrap">
          IA Vectorielle
        </span>
      </div>

      {/* Advanced Filter Box */}
      <div className="bg-white p-4 rounded-2xl border border-[#eaedff] flex flex-wrap gap-4 items-center shadow-sm" id="documents-filter-bar">
        {/* Search Field */}
        <div className="flex-1 min-w-[260px] relative">
          <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400 shrink-0" size={18} />
          <input 
            type="text"
            placeholder="Rechercher par nom, texte extrait ou résumé..."
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setCurrentPage(1);
            }}
            className="w-full bg-slate-50 border border-[#eaedff] rounded-xl pl-10 pr-4 py-2.5 text-sm outline-none focus:ring-2 focus:ring-[#3525cd]/15 focus:bg-white transition-all text-[#131b2e]"
          />
        </div>
        {/* Class/Category Select */}
        <div className="flex items-center gap-2">
          <select 
            value={selectedCategory} 
            onChange={(e) => {
              setSelectedCategory(e.target.value);
              setCurrentPage(1);
            }}
            className="bg-white border border-[#eaedff] rounded-xl px-4 py-2.5 text-xs font-semibold text-[#131b2e] focus:outline-none cursor-pointer hover:bg-slate-50 transition-colors"
          >
            <option value="Tous">Toutes Catégories</option>
            {availableCategories.map(cat => (
              <option key={cat} value={cat}>{cat}</option>
            ))}
          </select>

          {/* Status Select */}
          <select 
            value={selectedStatus}
            onChange={(e) => {
              setSelectedStatus(e.target.value);
              setCurrentPage(1);
            }}
            className="bg-white border border-[#eaedff] rounded-xl px-4 py-2.5 text-xs font-semibold text-[#131b2e] focus:outline-none cursor-pointer hover:bg-slate-50 transition-colors"
          >
            <option value="Tous">Tous Statuts</option>
            <option value="Traité">Traité</option>
            <option value="En cours">En cours</option>
            <option value="En révision">En révision</option>
            <option value="Erreur">Erreur</option>
          </select>
        </div>
      </div>

      {/* Semantic Results Panel — shown instead of table when active */}
      {semanticResults !== null && (
        <div className="bg-white rounded-2xl border border-[#eaedff] overflow-hidden shadow-sm">
          <div className="px-6 py-4 border-b border-[#eaedff] flex items-center justify-between bg-[#faf8ff]">
            <span className="text-xs font-bold text-[#464555] uppercase tracking-widest">
              Résultats sémantiques — {semanticResults.length} document(s) trouvé(s)
            </span>
            {semanticError && <span className="text-xs text-red-500">{semanticError}</span>}
          </div>
          {semanticResults.length === 0 && !semanticLoading ? (
            <p className="px-6 py-8 text-sm text-slate-400 italic text-center">
              Aucun document correspondant à votre recherche.
            </p>
          ) : (
            <div className="divide-y divide-[#eaedff]">
              {semanticResults.map((r) => {
                const pct = Math.round(r.score * 100);
                const scoreColor = pct >= 80 ? "text-[#006c49] bg-[#6cf8bb]/20" : pct >= 60 ? "text-[#684000] bg-[#ffddb8]/40" : "text-[#ba1a1a] bg-[#ffdad6]";
                return (
                  <div key={r.doc_id} className="flex items-start gap-4 px-6 py-4 hover:bg-[#faf8ff] transition-colors group">
                    <div className="p-2 bg-[#3525cd]/10 rounded-lg text-[#3525cd] shrink-0 mt-0.5">
                      <FileText size={16} />
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <p className="text-sm font-semibold text-[#1e293b] truncate">{r.filename}</p>
                        <span className="text-[10px] font-bold uppercase px-2 py-0.5 bg-[#4f46e5]/10 text-[#4f46e5] rounded">{r.doc_type}</span>
                      </div>
                      <p className="text-xs text-[#464555] mt-1 line-clamp-2 leading-relaxed">{r.snippet}</p>
                    </div>
                    <span className={`text-xs font-bold px-2.5 py-1 rounded-full shrink-0 ${scoreColor}`}>
                      {pct}%
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Main Datagrid — hidden when semantic search is active */}
      {semanticResults === null && (
      <div className="bg-white rounded-3xl border border-[#eaedff] overflow-hidden shadow-sm" id="documents-grid-table">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[800px]">
            <thead>
              <tr className="bg-[#faf8ff] text-[#464555] text-xs font-bold uppercase tracking-wider border-b border-[#eaedff]">
                <th className="px-6 py-4 w-16 text-center">#</th>
                <th className="px-6 py-4">Nom de Fichier</th>
                <th className="px-6 py-4">Catégorie</th>
                <th className="px-6 py-4">Confiance IA</th>
                <th className="px-6 py-4">Date de Traitement</th>
                <th className="px-6 py-4">Statut</th>
                <th className="px-6 py-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#eaedff]">
              {paginatedDocs.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-6 py-12 text-center text-[#464555] text-sm">
                    Aucun document ne correspond à vos filtres de recherche.
                  </td>
                </tr>
              ) : (
                paginatedDocs.map((doc, idx) => {
                  const globalIdx = (currentPage - 1) * itemsPerPage + idx + 1;
                  
                  // Score-based coloring
                  const confidencePercent = Math.round(doc.confidence * 100);
                  let scoreColor = "text-[#ba1a1a] bg-[#ffdad6]"; // Red
                  let scoreBar = "bg-[#ba1a1a]";
                  if (doc.confidence >= 0.8) {
                    scoreColor = "text-[#006c49] bg-[#6cf8bb]/20"; // Green
                    scoreBar = "bg-[#006c49]";
                  } else if (doc.confidence >= 0.5) {
                    scoreColor = "text-[#684000] bg-[#ffddb8]/40"; // Yellow
                    scoreBar = "bg-[#f59e0b]";
                  }

                  // Status options badges
                  let badgeColor = "bg-slate-100 text-slate-700";
                  if (doc.status === "Traité") badgeColor = "bg-emerald-50 text-emerald-700 border-emerald-100";
                  if (doc.status === "En cours" || doc.status === "En révision") badgeColor = "bg-amber-50 text-amber-700 border-amber-100";
                  if (doc.status === "Erreur") badgeColor = "bg-rose-50 text-rose-700 border-rose-100";

                  return (
                    <tr 
                      key={doc.id} 
                      className="hover:bg-[#faf8ff] transition-all duration-150 group cursor-pointer"
                      onClick={() => onViewDoc(doc.id)}
                    >
                      <td className="px-6 py-4 text-xs font-mono text-[#464555] text-center">
                        {String(globalIdx).padStart(2, "0")}
                      </td>
                      <td className="px-6 py-4">
                        <div className="flex items-center gap-2.5">
                          <span className="p-2 bg-purple-50 text-[#3525cd] rounded-lg shrink-0">
                            <FileText size={16} />
                          </span>
                          <span className="font-semibold text-[#1e293b] truncate max-w-[220px] group-hover:text-[#3525cd] transition-colors">
                            {doc.name}
                          </span>
                        </div>
                      </td>
                      <td className="px-6 py-4">
                        <span className="text-xs font-semibold text-[#1e293b]">
                          {doc.category || "Autre"}
                        </span>
                      </td>
                      <td className="px-6 py-4">
                        <div className="flex items-center gap-2">
                          <div className="w-16 bg-slate-100 h-1.5 rounded-full overflow-hidden shrink-0">
                            <div className={`h-full ${scoreBar}`} style={{ width: `${confidencePercent}%` }} />
                          </div>
                          <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${scoreColor}`}>
                            {confidencePercent}%
                          </span>
                        </div>
                      </td>
                      <td className="px-6 py-4 text-xs text-[#464555]">
                        {doc.date}
                      </td>
                      <td className="px-6 py-4">
                        <span className={`px-2.5 py-1 border text-[11px] font-bold rounded-lg ${badgeColor} capitalize`}>
                          {doc.status}
                        </span>
                      </td>
                      <td className="px-6 py-4 text-right" onClick={(e) => e.stopPropagation()}>
                        <div className="flex justify-end gap-1.5">
                          {/* Details View */}
                          <button 
                            onClick={() => onViewDoc(doc.id)} 
                            className="p-2 text-slate-500 hover:bg-slate-100 hover:text-[#3525cd] transition-all rounded-lg"
                            title="Consulter"
                          >
                            <Eye size={15} />
                          </button>
                          {/* Export stub */}
                          <button 
                            onClick={() => handleDownloadStub(doc.name, doc.extractedText)}
                            className="p-2 text-slate-500 hover:bg-slate-100 hover:text-[#006c49] transition-all rounded-lg"
                            title="Télécharger l'OCR"
                          >
                            <Download size={15} />
                          </button>
                          {/* Delete Item */}
                          <button 
                            onClick={() => onDeleteDoc(doc.id)}
                            className="p-2 text-slate-500 hover:bg-slate-100 hover:text-red-600 transition-all rounded-lg"
                            title="Supprimer"
                          >
                            <Trash2 size={15} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Dynamic Pagination Bar */}
        <div className="px-6 py-4 flex items-center justify-between border-t border-[#eaedff] bg-[#faf8ff] text-slate-500 text-xs font-medium">
          <p>
            Affichage de {totalItems === 0 ? 0 : (currentPage - 1) * itemsPerPage + 1}-
            {Math.min(currentPage * itemsPerPage, totalItems)} sur {totalItems} document(s)
          </p>
          <div className="flex items-center gap-2">
            <button 
              disabled={currentPage === 1}
              onClick={() => handlePageChange("prev")}
              className="p-2 border border-[#eaedff] rounded-lg bg-white hover:bg-slate-50 disabled:opacity-30 disabled:hover:bg-white transition-all cursor-pointer"
            >
              <ChevronLeft size={16} />
            </button>
            <span className="px-3 py-1 bg-[#3525cd] text-white rounded-lg font-bold">
              {currentPage}
            </span>
            <button 
              disabled={currentPage === totalPages}
              onClick={() => handlePageChange("next")}
              className="p-2 border border-[#eaedff] rounded-lg bg-white hover:bg-slate-50 disabled:opacity-30 disabled:hover:bg-white transition-all cursor-pointer"
            >
              <ChevronRight size={16} />
            </button>
          </div>
        </div>
      </div>

      )} {/* end semanticResults === null */}

      {/* AI Smart Advisory Card */}
      <div className="p-6 bg-[#3525cd]/5 rounded-2xl border border-[#eaedff] flex gap-4 shadow-sm" id="ai-smart-advice-banner">
        <span className="p-3 bg-[#3525cd]/10 rounded-xl text-[#3525cd] shrink-0 h-fit">
          <Sparkles size={20} />
        </span>
        <div className="space-y-1">
          <h4 className="font-bold text-[#1e293b] text-sm">Aperçu AI Intelligent</h4>
          <p className="text-sm text-[#464555] leading-relaxed">
            L'intelligence artificielle a identifié une tendance : environ 85% de vos classements de documents récents sont qualifiés de fichiers administratifs.
            Souhaitez-vous configurer un workflow d'automatisation des dossiers d'archives ?
          </p>
        </div>
      </div>
    </div>
  );
}
