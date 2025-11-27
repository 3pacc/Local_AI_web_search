import ollama
import sys_msgs
import requests
import trafilatura
from bs4 import BeautifulSoup
from colorama import init, Fore, Style
import re
from urllib.parse import urlparse, parse_qs, unquote
from collections import OrderedDict

# Initialiser colorama
init(autoreset=True)

# Historique de la conversation
assistant_convo = [sys_msgs.assistant_msgs]

# Regex pour les contacts
PHONE_PATTERNS = [
    re.compile(r"\+?\d[\d\s().-]{8,}"),
    re.compile(r"\b0\d(?:[\s.-]?\d){8}\b")
]
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SIRET_PATTERN = re.compile(r"\b\d{14}\b")

# Domaines d'annuaires à pénaliser dans le classement
DIRECTORY_HINT_DOMAINS = [
    'societe', 'annuaire', 'kompass', 'pagesjaunes', 'linkedin',
    'datanyze', 'hoodspot', 'verif', 'infogreffe', 'manageo', 'entreprises.data',
    'indeed', 'glassdoor', 'pappers'
]


def extract_contact_details(text: str) -> dict:
    """Extrait les téléphones et emails d'un bloc de texte."""
    details = {
        'phones': set(),
        'emails': set()
    }
    if not text:
        return details
    
    # Limiter l'analyse pour la performance
    snippet = text[:20000] 
    
    for pattern in PHONE_PATTERNS:
        for match in pattern.findall(snippet):
            details['phones'].add(match.strip())
            
    for match in EMAIL_PATTERN.findall(snippet):
        details['emails'].add(match.strip())
        
    return details


def has_contact_info(text: str) -> bool:
    """Vérifie si le texte contient des infos de contact."""
    details = extract_contact_details(text)
    return bool(details['phones'] or details['emails'])


def format_context(page_link: str, source_text: str, snippet_text: str | None = None) -> str:
    """Met en forme le contexte pour l'IA."""
    details = extract_contact_details(source_text)
    phones = sorted(details['phones'])
    emails = sorted(details['emails'])
    
    contact_summary = []
    if phones:
        contact_summary.append('Phones: ' + ', '.join(phones))
    if emails:
        contact_summary.append('Emails: ' + ', '.join(emails))
        
    summary_block = '\n'.join(contact_summary) if contact_summary else 'Phones/Emails not detected in source.'
    
    formatted = [f'URL: {page_link}']
    formatted.append(f'CONTACT SUMMARY:\n{summary_block}')
    
    if snippet_text:
        formatted.append(f'SNIPPET:\n{snippet_text}')
        
    truncated = source_text[:15000]
    formatted.append(f'CONTENT (truncated):\n{truncated}')
    
    return '\n\n'.join(formatted)


def resolve_result_link(link: str) -> str:
    """Nettoie les liens de DuckDuckGo."""
    if link.startswith('//'):
        link = 'https:' + link
    if 'duckduckgo.com/l/' in link:
        parsed = urlparse(link)
        uddg_values = parse_qs(parsed.query).get('uddg')
        if uddg_values:
            link = unquote(uddg_values[0])
    return link


def extract_company_keywords(prompt: str) -> list[str]:
    """Extrait les mots-clés (noms) du prompt."""
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{3,}", prompt)
    stopwords = {
        'contact', 'contacts', 'information', 'informations', 'about', 'located',
        'company', 'entreprise', 'entreprises', 'service', 'telephone',
        'email', 'adresse', 'adress', 'get', 'want', 'cherche', 'trouver', 'please',
        'siret'
    }
    keywords = []
    for word in words:
        w = word.lower()
        if w not in stopwords:
            keywords.append(w)
    return list(OrderedDict.fromkeys(keywords))[:5]


def rank_search_results(results: list[dict], prompt: str) -> list[dict]:
    """Classe les résultats de recherche."""
    keywords = extract_company_keywords(prompt)
    ranked = []
    
    for idx, item in enumerate(results):
        link = resolve_result_link(item['link'])
        parsed = urlparse(link)
        domain = parsed.netloc.lower()
        path = parsed.path.lower()
        
        keyword_hits = sum(1 for kw in keywords if kw and (kw in domain or kw in path))
        directory_hint = any(hint in domain for hint in DIRECTORY_HINT_DOMAINS)
        official_hint = keyword_hits > 0 and not directory_hint
        
        # Score : (officiel?, pas annuaire?, nb mots-clés, longueur domaine)
        score = (
            2 if official_hint else (1 if keyword_hits > 0 else 0),
            -int(directory_hint),
            keyword_hits,
            -len(domain)
        )
        ranked.append((score, -idx, {**item, 'resolved_link': link}))

    ranked.sort(reverse=True)
    return [item for _, _, item in ranked]


def derive_company_from_results(results: list[dict]) -> str | None:
    """Tente d'extraire le nom de l'entreprise depuis les snippets."""
    for item in results:
        snippet = item.get('search_description') or ''
        if not snippet:
            continue
        name = extract_company_name(snippet)
        if name:
            return name
    return None


def extract_company_name(text: str) -> str | None:
    """Utilise l'IA pour extraire le nom d'une entreprise d'un snippet."""
    sys_msg = "You extract the official company name from snippets of French business registry results. Respond with only the company name, no punctuation."
    prompt = f"Snippet:\n{text}\n\nCompany name:"
    
    print(f"{Fore.CYAN}Extracting name from text: '{text[:200]}...'")
    
    try:
        response = ollama.chat(
            model="gpt-oss:120b-cloud", # Adaptez le modèle si nécessaire
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
        )
        name = response['message']['content'].strip()
        return name if name and len(name.split()) <= 8 else None
    except Exception as e:
        print(f"{Fore.RED}Error extracting company name: {e}{Style.RESET_ALL}")
        return None


def resolve_company_from_siret(siret: str) -> str | None:
    """Étape 1a: Tente de trouver le nom de l'entreprise via le SIRET."""
    query = f"{siret} raison sociale"
    results = duckduckgo_search(query)
    ranked = rank_search_results(results, siret)
    
    for item in ranked[:5]:
        snippet = item.get('search_description') or ''
        if snippet:
            name = extract_company_name(snippet)
            if name:
                return name
    return None


def search_or_not():
    """Décide s'il faut lancer une recherche web."""
    sys_msg = sys_msgs.search_or_not_msg
    
    try:
        response = ollama.chat(
            model="gpt-oss:120b-cloud", # Adaptez le modèle
            messages=[{"role": "system", "content": sys_msg}, assistant_convo[-1]],
        )
        content = response['message']['content']
        return 'true' in content.lower()
    except Exception as e:
        print(f"{Fore.RED}Error in search_or_not: {e}{Style.RESET_ALL}")
        return False # Prudence


def query_generator(prompt_override: str | None = None):
    """Génère la requête de recherche."""
    sys_msg = sys_msgs.query_msg
    prompt_text = prompt_override if prompt_override is not None else assistant_convo[-1]["content"]
    
    contact_keywords = ['contact', 'téléphone', 'telephone', 'phone', 'email', 'mail', 'adresse', 'address', 'coordonnées', 'coordonnees']
    is_contact_query = any(keyword in prompt_text.lower() for keyword in contact_keywords)
    
    if is_contact_query:
        enhanced_prompt = f"{prompt_text}\n\nIMPORTANT: The user is requesting contact information. Prioritize finding the official company website by including the company name with 'website' or 'site officiel' in the search query."
        query_message = f'CREATE A SEARCH QUERY FOR THIS PROMPT: \n{enhanced_prompt}'
    else:
        query_message = f'CREATE A SEARCH QUERY FOR THIS PROMPT: \n{prompt_text}'

    try:
        response = ollama.chat(
            model="gpt-oss:120b-cloud", # Adaptez le modèle
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": query_message}]
        )
        generated_query = response['message']['content'].strip()
        
        # Logique de fallback si l'IA oublie "website" pour une requête de contact
        if is_contact_query and 'website' not in generated_query.lower() and 'site' not in generated_query.lower():
            words = prompt_text.split()
            company_words = [w for w in words if w and w[0].isupper()][:3] 
            if company_words:
                company_name = ' '.join(company_words)
                generated_query = f"{company_name} website {generated_query}"
        
        return generated_query
    except Exception as e:
        print(f"{Fore.RED}Error in query_generator: {e}{Style.RESET_ALL}")
        return prompt_text # Fallback


def duckduckgo_search(query, max_results: int = 10):
    """Effectue une recherche DuckDuckGo HTML."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    # Ajout de &kl=fr-fr pour forcer les résultats français
    url = f'https://duckduckgo.com/html/?q={requests.utils.quote(query)}&kl=fr-fr'
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"{Fore.RED}Error during DuckDuckGo search: {e}{Style.RESET_ALL}")
        return []

    soup = BeautifulSoup(response.text, 'html.parser')
    results = []

    for i, result in enumerate(soup.find_all('div', class_='result'), start=1):
        if i > max_results:
            break

        title_tag = result.find('a', class_='result__a')
        if not title_tag or not title_tag.get('href'):
            continue

        link = title_tag['href']
        snippet_tag = result.find('div', class_='result__snippet')
        snippet = snippet_tag.text.strip() if snippet_tag else 'No description available'

        results.append({
            'id': i,
            'link': link,
            'search_description': snippet
        })
    return results


def best_search_result(s_results, query):
    """(Obsolète ?) Fonction pour choisir le meilleur résultat via IA."""
    sys_msg = sys_msgs.best_search_msg
    best_msg = f'SEARCH_RESULT: {s_results} \nUSER_PROMPT: {assistant_convo[-1]["content"]} \nSEARCH_QUERY: {query}'

    for _ in range(2):
        try:
            response = ollama.chat(
                model="gpt-oss:120b-cloud", # Adaptez le modèle
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": best_msg}]
            )
            return int(response['message']['content'])
        except Exception:
            continue
    return 0


def scrape_webpage(url):
    """Scrape le contenu textuel d'une URL en utilisant BeautifulSoup."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept-Language': 'fr-FR,fr;q=0.9,en-US;q=0.8,en;q=0.7',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8'
    }
    try:
        # 1. Télécharger la page avec requests
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        html_content = response.text

        # 2. Parser le HTML avec BeautifulSoup
        soup = BeautifulSoup(html_content, 'html.parser')

        # 3. Retirer les éléments inutiles (scripts, styles, etc.)
        for script_or_style in soup(["script", "style", "nav", "footer", "header"]):
            script_or_style.decompose()

        # 4. Extraire tout le texte restant du corps (body)
        # separator=' ' évite que les mots soient collés
        # strip=True nettoie les espaces blancs au début et à la fin
        text = soup.body.get_text(separator=' ', strip=True)
        
        # 5. Renvoyer le texte s'il n'est pas vide
        return text if text else None
        
    except Exception as e:
        print(f"{Fore.YELLOW}Failed to scrape {url}: {e}{Style.RESET_ALL}")
        return None


def gather_context(search_results: list[dict], query: str, require_contact: bool, prompt_hint: str):
    """Parcourt les résultats et scrape jusqu'à trouver un contexte valide."""
    local_results = search_results.copy()

    while local_results:
        current_result = local_results.pop(0)
        try:
            page_link = current_result.get('resolved_link') or resolve_result_link(current_result['link'])
        except Exception:
            print(f'{Fore.LIGHTRED_EX}FAILED TO RESOLVE LINK, SKIPPING.{Style.RESET_ALL}')
            continue

        snippet_text = current_result.get('search_description') or ''
        
        # 1. Vérifier le snippet d'abord (si pertinent)
        if snippet_text and (not require_contact or has_contact_info(snippet_text)):
            if contains_data_needed(snippet_text, query, require_contact, prompt_hint, is_snippet=True):
                print(f'{Fore.LIGHTGREEN_EX}USING SEARCH SNIPPET FOR: {page_link}{Style.RESET_ALL}')
                return format_context(page_link, snippet_text, snippet_text)

        # 2. Si le snippet ne suffit pas, scraper la page
        page_text = scrape_webpage(page_link)
        if not page_text:
            print(f'{Fore.LIGHTRED_EX}FAILED TO SCRAPE OR PAGE IS EMPTY, SKIPPING: {page_link}{Style.RESET_ALL}')
            continue
            
        print(f'{Fore.LIGHTGREEN_EX}FOUND DATA SCRAPED FROM: {page_link}{Style.RESET_ALL}')

        if contains_data_needed(search_content=page_text, query=query, require_contact=require_contact, prompt_hint=prompt_hint):
            return format_context(page_link, page_text, snippet_text)
            
    return None # Aucun contexte trouvé


def ai_search(user_prompt: str):
    """Logique principale de recherche en 2 étapes."""
    contexts = []
    siret_match = SIRET_PATTERN.search(user_prompt)
    resolved_company = None
    stage1_context = None # Initialiser
    
    # --- LOGIQUE SIRET (2 ÉTAPES) ---
    if siret_match:
        siret_value = siret_match.group()
        
        # Étape 1a: Résoudre le nom via "raison sociale"
        resolved_company = resolve_company_from_siret(siret_value)
        if resolved_company:
            print(f'{Fore.LIGHTGREEN_EX}RESOLVED COMPANY NAME FROM SIRET: {resolved_company}{Style.RESET_ALL}')

        # Étape 1b: Rechercher le SIRET pour le contexte légal
        stage1_query = f"{siret_value} SIRET"
        print(f'{Fore.LIGHTGREEN_EX}RUNNING SIRET LOOKUP QUERY: {stage1_query}{Style.RESET_ALL}')
        stage1_results = duckduckgo_search(stage1_query, max_results=5)
        stage1_results = rank_search_results(stage1_results, stage1_query)
        print(f'{Fore.LIGHTGREEN_EX}FOUND {len(stage1_results)} STAGE 1 RESULTS.{Style.RESET_ALL}')
        
        # Extraire le contexte (infos légales)
        stage1_context = gather_context(stage1_results, stage1_query, require_contact=False, prompt_hint=user_prompt)
        if stage1_context:
            contexts.append(stage1_context)
            
        # Étape 1c: Tentative de déduction du nom (si 1a a échoué)
        if not resolved_company:
            derived_company = derive_company_from_results(stage1_results) # Utilise les snippets
            if derived_company:
                resolved_company = derived_company
                print(f'{Fore.LIGHTGREEN_EX}DERIVED COMPANY NAME FROM SNIPPETS: {resolved_company}{Style.RESET_ALL}')

        # *** ÉTAPE 1d (CORRECTIF) ***
        # Si le nom n'est toujours pas trouvé, tenter de l'extraire du contexte complet de l'Étape 1
        if not resolved_company and stage1_context:
            print(f'{Fore.LIGHTGREEN_EX}ATTEMPTING TO EXTRACT NAME FROM FULL STAGE 1 CONTEXT...{Style.RESET_ALL}')
            # Récupérer le texte brut du contexte
            context_text = stage1_context.split('CONTENT (truncated):\n')[-1] 
            name_from_context = extract_company_name(context_text[:5000]) # Analyser les 5000 premiers caractères
            if name_from_context:
                resolved_company = name_from_context
                print(f'{Fore.LIGHTGREEN_EX}DERIVED COMPANY NAME FROM FULL CONTEXT: {resolved_company}{Style.RESET_ALL}')

        # --- Étape 2: Recherche de contact (si nom trouvé) ---
        if resolved_company:
            stage2_query = f"{resolved_company} site officiel contact"
            print(f'{Fore.LIGHTGREEN_EX}RUNNING CONTACT QUERY: {stage2_query}{Style.RESET_ALL}')
            stage2_results = duckduckgo_search(stage2_query, max_results=5)
            stage2_results = rank_search_results(stage2_results, stage2_query)
            print(f'{Fore.LIGHTGREEN_EX}FOUND {len(stage2_results)} STAGE 2 RESULTS.{Style.RESET_ALL}')
            
            # Extraire le contexte (infos de contact), cette fois 'require_contact=True'
            stage2_context = gather_context(stage2_results, stage2_query, require_contact=True, prompt_hint=user_prompt)
            if stage2_context:
                contexts.append(stage2_context)

        # Si on a trouvé des contextes (légal et/ou contact), on les retourne
        if contexts:
            return '\n\n---\n\n'.join(contexts)

    # --- LOGIQUE DE RECHERCHE NORMALE (SI PAS SIRET ou SI ÉCHEC SIRET) ---
    print(f'{Fore.LIGHTRED_EX}GENRATING STANDARD SEARCH QUERY.{Style.RESET_ALL}')
    query_base = user_prompt
    if resolved_company and resolved_company.lower() not in user_prompt.lower():
        query_base = f'{user_prompt}\nCOMPANY_NAME: {resolved_company}'
        
    search_query = query_generator(prompt_override=query_base)
    search_query = search_query.strip().strip('\'"') # Nettoyer les guillemets

    print(f'{Fore.LIGHTGREEN_EX}SEARCHING DuckDuckGo FOR: {search_query}{Style.RESET_ALL}')
    search_results = duckduckgo_search(search_query)
    search_results = rank_search_results(search_results, resolved_company or user_prompt)
    print(f'{Fore.LIGHTGREEN_EX}FOUND {len(search_results)} SEARCH RESULT.{Style.RESET_ALL}')
    
    # Tenter de trouver des contacts
    default_context = gather_context(search_results, search_query, require_contact=True, prompt_hint=user_prompt)
    return default_context


def contains_data_needed(search_content, query, require_contact: bool = True, prompt_hint: str | None = None, is_snippet: bool = False):
    """Vérifie si le texte scrappé est pertinent."""
    sys_msg = sys_msgs.contains_data_msg
    user_prompt_text = prompt_hint if prompt_hint is not None else assistant_convo[-1]["content"]
    needed_prompt = f'PAGE_TEXT: {search_content} \nUSER_PROMPT: {user_prompt_text} \nSEARCH_QUERY: {query}'

    try:
        response = ollama.chat(
            model="gpt-oss:120b-cloud", # Adaptez le modèle
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": needed_prompt}]
        )
        content = response['message']['content']
        verdict = 'true' in content.lower()
    except Exception as e:
        print(f"{Fore.RED}Error in contains_data_needed: {e}{Style.RESET_ALL}")
        verdict = False # Prudence

    if not verdict:
        print(f'{Fore.LIGHTRED_EX}DATA NOT RELEVANT.{" (Snippet)" if is_snippet else ""}{Style.RESET_ALL}')
        return False

    # Si c'est juste un snippet, on ne peut pas être sûr qu'il manque des contacts
    if is_snippet:
        return True

    # Si c'est une page complète, on vérifie la présence de contacts si requis
    if require_contact and not has_contact_info(search_content):
        print(f'{Fore.LIGHTRED_EX}DATA MISSING CONTACT INFO.{Style.RESET_ALL}')
        return False

    print(f'{Fore.LIGHTGREEN_EX}DATA FOUND FOR QUERY: {query}.{Style.RESET_ALL}')
    return True


def stream_assistant_response(prompt):
    """Génère la réponse de l'assistant en streaming."""
    global assistant_convo
    
    try:
        response_stream = ollama.chat(
            model="gpt-oss:120b-cloud", # Adaptez le modèle
            messages=assistant_convo,
            stream=True)

        complete_response = ''
        print('ASSISTANT: ')

        for chunk in response_stream:
            print(f'{Fore.WHITE}{chunk['message']['content']}{Style.RESET_ALL}', end='', flush=True)
            complete_response += chunk['message']['content']

        assistant_convo.append({"role": "assistant", "content": complete_response})
        print('\n\n')
        
    except Exception as e:
        print(f"{Fore.RED}Error streaming response: {e}{Style.RESET_ALL}")
        # Gérer l'erreur, peut-être ajouter un message d'erreur à l'historique
        error_msg = "Je suis désolé, une erreur est survenue lors de la génération de ma réponse."
        assistant_convo.append({"role": "assistant", "content": error_msg})
        print(f'ASSISTANT: \n{Fore.WHITE}{error_msg}{Style.RESET_ALL}\n\n')


def main():
    """Boucle principale du chat."""
    global assistant_convo

    while True:
        try:
            prompt = input(f'{Fore.LIGHTGREEN_EX}USER: \n')
        except EOFError:
            break # Permet de quitter avec Ctrl+D
        if not prompt:
            continue
            
        assistant_convo.append({"role": "user", "content": prompt})
        
        if search_or_not():
            context = ai_search(prompt)
            assistant_convo = assistant_convo [:-1] # Retirer le prompt simple

            if context:
                prompt_with_context = f'SEARCH RESULT: {context} \n\nUSER_PROMPT: {prompt}'
            else:
                # Gérer l'échec de la recherche
                prompt_with_context = (
                    f'USER_PROMPT: \n{prompt} \n\nFAILED SEARCH: \nThe'
                    'AI search model was unable to extract any reliable data. Explain that ' 
                    'and ask if the user would like you to search again or respond'
                    'without web search context. Do not respond if a search was needed ' 
                    'and you are getting this message with anything but the above request '
                    'of how the user would like to proceed'
                )
            
            assistant_convo.append({"role": "user", "content": prompt_with_context})
            
        stream_assistant_response(prompt)

if __name__ == '__main__':
    main()