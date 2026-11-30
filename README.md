# chatbot

<img width="1914" height="950" alt="image" src="https://github.com/user-attachments/assets/e9289706-289d-41e0-9bb2-9ab2387011f2" />

# CloudOps AI Assistant 🤖

Assistente virtual baseado em Inteligência Artificial Generativa, desenvolvido para apoiar atividades de **Service Desk e Cloud Operations (CloudOps)**.

O projeto utiliza um modelo de linguagem executado localmente por meio do Ollama, permitindo interações técnicas, orientação para troubleshooting e apoio à triagem de incidentes.

## 🎯 Objetivo

Desenvolver um assistente inteligente capaz de interpretar solicitações técnicas, orientar usuários na identificação de problemas e auxiliar no processo de abertura e organização de chamados.

A proposta é explorar a integração entre Python e modelos de linguagem locais, criando uma solução que possa evoluir para um ambiente de operações de TI mais automatizado.

## 🛠️ Tecnologias utilizadas

- **Python** — lógica da aplicação e integração com o modelo de IA.
- **Ollama** — execução local do modelo de linguagem.
- **Qwen 3 4B** — modelo de linguagem utilizado.
- **HTML5** — estrutura da interface.
- **CSS3** — estilização e identidade visual.
- **JavaScript** — interatividade da aplicação.
- **SQLite** — armazenamento local de informações, conforme implementação.

## 🏗️ Arquitetura

A aplicação utiliza uma arquitetura local, na qual o Python faz a comunicação com o Ollama por meio de sua API.

```text
CloudOps AI Assistant
│
├── bot.py
│   └── Backend e integração com o Ollama
│
├── index.html
│   └── Interface principal
│
├── css/
│   └── style.css
│       └── Estilização da aplicação
│
├── js/
│   └── script.js
│       └── Interatividade do chatbot
│
├── requirements.txt
│   └── Dependências externas do Python
│
├── .gitignore
│   └── Arquivos ignorados pelo Git
│
└── README.md
    └── Documentação do projeto
```

## ⚙️ Pré-requisitos

Antes de executar o projeto, é necessário ter:

- Python 3.10 ou superior.
- [Ollama](https://ollama.com/) instalado.
- Modelo Qwen 3 4B disponível localmente.

## 🚀 Como executar

**1. Clone o repositório**

```bash
git clone https://github.com/vihalbertino/chatbot.git
```

**2. Entre na pasta do projeto**

```bash
cd chatbot
```

**3. Crie um ambiente virtual**

```bash
python -m venv .venv
```

**4. Ative o ambiente virtual**

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

**5. Instale as dependências**

```bash
pip install -r requirements.txt
```

**6. Baixe o modelo no Ollama**

```bash
ollama pull qwen3:4b
```

**7. Inicie o Ollama**

```bash
ollama serve
```

Caso o Ollama já esteja em execução no Windows, não é necessário iniciar novamente.

**8. Execute a aplicação**

```bash
python bot.py
```

Acesse o endereço local apresentado pelo servidor no terminal.

## 🧠 Modelo de IA

O projeto utiliza o **Qwen 3 4B**, executado localmente pelo Ollama.

Essa abordagem permite trabalhar com modelos de linguagem sem depender de uma API externa de IA, mantendo o processamento no próprio ambiente de desenvolvimento.

## 🔮 Melhorias planejadas

- [ ] Aprimorar a interpretação de solicitações técnicas.
- [ ] Implementar fluxo estruturado de abertura e classificação de chamados.
- [ ] Implementar histórico de conversas.
- [ ] Integrar base de conhecimento para respostas contextualizadas (RAG).
- [ ] Expandir conhecimentos sobre AWS, Linux, Windows, redes e bancos de dados.
- [ ] Implementar persistência e consulta de chamados.
- [ ] Ad
