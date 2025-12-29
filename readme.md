Modulärt AI-agentssystem

Ett kreativt sandbox-projekt för AI-agenter – kombinera kraften hos LLM:er med en strukturerad, modulär arkitektur! 🎨🤖

Välkommen till Modulärt AI-agentssystem. Detta projekt syftar till att inspirera till kreativ kodning med AI-agenter samtidigt som koden hålls ren och modulär. Här får du en robust grundstruktur där du kan experimentera med egna agenter, verktyg och kunskapsdatabaser utan att tappa översikten.

Funktioner 🌟

Flexibla AI-agenter: Bygg olika typer av agenter – från enkla OpenAI-drivna assistenter till komplexa flerstegs-agent flows med planerare och verktyg. Alla agenter delar gemensamma basfunktioner för enkel vidareutveckling.

Verktygsintegration: Koppla på kraftfulla verktyg som webbsök (SerpAPI), papersökning (arXiv) eller kalkylering. Agenterna kan när som helst använda verktygen för att hämta fakta eller utföra beräkningar.

Knowledge Retrieval (RAG): Genom LlamaIndex kan agenterna indexera och återvinna information från dina egna dokument. Ställ en fråga och låt agenten gräva fram relevanta rapporter, artiklar eller anteckningar att basera svaret på.

First Principles-exempel: En inbyggd agent demonstrerar förstprincipers resonemang – den bryter ned komplexa problem i grundläggande delar, löser varje del med sökningar och bygger upp svaret steg för steg. Perfekt för forskning och analys!

Modulär kodbas: Tydlig mappstruktur och separation av ansvar gör det lätt att förlänga och underhålla projektet. Lägg till nya verktyg eller agenttyper utan att röra befintlig kod. Kreativitet och struktur i skön harmoni.

Vision 🐍🤖

Idén med Modulärt AI-agentssystem är att ge utvecklare en lekplats där man både kan vara innovativ och ha ordning och reda. Vi uppmuntrar dig att experimentera, testa galna idéer med AI-agenter, och samtidigt dra nytta av den stabila basen. Med en modulär arkitektur blir det enkelt att dela upp problem, återanvända kod och samarbeta med andra.



modular_agent_system/
├── agents/
│   ├── __init__.py
│   ├── base_agent.py
│   ├── simple_agent.py
│   ├── multi_step_agent.py
│   ├── first_principles_agent.py
│   └── utils.py
├── tools/
│   ├── __init__.py
│   ├── web_search.py
│   ├── paper_search.py
│   └── ... (additional tool modules)
├── retrieval/
│   ├── __init__.py
│   ├── index_manager.py
│   ├── data_extraction.py
│   └── rag_retriever.py
├── examples/
│   └── first_principles_agent_example.py
├── tests/
│   ├── test_agents.py
│   ├── test_retrieval.py
│   └── ... (other tests)
├── README.md
└── requirements.txt
