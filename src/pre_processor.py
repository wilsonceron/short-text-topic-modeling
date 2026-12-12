#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multilingual preprocessing for very short social-media posts.

Uppercases the text, removes URLs, numbers, accents, punctuation,
mentions, hashtags, emojis and reserved words, joins known compound
expressions (for example ``BOM_DIA``) and normalizes domain vocabulary
from the original Portuguese/Spanish fact-checking studies. Optional
Portuguese stopword removal and RSLP stemming are applied on request.
"""

import unicodedata
import nltk
import re
import sys
import preprocessor as p
from nltk.stem import RSLPStemmer
from nltk.corpus import stopwords
from collections import Counter
import argparse
from argparse import RawTextHelpFormatter

#https://pypi.org/project/tweet-preprocessor/
#https://www.linkedin.com/pulse/classifica%C3%A7%C3%A3o-de-textos-em-python-luiz-felipe-araujo-nunes


#p.OPT.SMILEY
p.set_options( p.OPT.EMOJI, p.OPT.MENTION,p.OPT.HASHTAG, p.OPT.RESERVED,p.OPT.NUMBER)

def remove_url(tweet):
	"""
	Remove URLs from the text with a regular expression.
	"""
	URL_PATTERN =	re.compile(r'(?i)\b((?:https?://|www\d{0,3}[.]|[a-z0-9.\-]+[.][a-z]{2,4}/)(?:[^\s()<>]+|\(([^\s()<>]+|(\([^\s()<>]+\)))*\))+(?:\(([^\s()<>]+|(\([^\s()<>]+\)))*\)|[^\s`!()\[\]{};:\'".,<>?]))')
	#URL_PATTERN  =	re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
	#		
	return URL_PATTERN.sub(r'', tweet)

def remove_accents(tweet): 
	"""
	Strip accents via Unicode NFKD normalization to ASCII.
	"""
	tweet	=	unicodedata.normalize('NFKD', tweet).encode('ASCII', 'ignore').decode()

	return tweet

def strip_punctuation(s):
	"""
	Remove punctuation characters from the string.
	"""
	punctuation = '!"#$&\'()*+,-./:;<=>?%@[\\]^_`{|}~…'
	return ''.join(c for c in s if c not in punctuation)
    
def format(tweet):
	"""
	Normalize one post into a list of uppercase tokens.

	Removes URLs, datetimes, numbers, accents, mentions, hashtags, emojis
	and punctuation, then joins/normalizes known compound expressions and
	domain vocabulary from the original studies. (Shadows the builtin
	``format`` inside this module, as in the research code.)
	"""

	tweet = tweet.upper()
	tweet	=	tweet.replace("Ç","XCEDILHAX")
	tweet	=	tweet.replace("PAÍS","XPAISX")
	
	regex = r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+'
	tweet= re.sub(regex, r' \g<0>', tweet)
	tweet = remove_url(tweet)
	tweet = re.sub(r'\d{4}\-\d{2}\-\d{2}\s+\d{1,2}\:\d{2}.*',"",tweet) # remove datetime
	tweet = re.sub(r" \d+", " ",tweet) #remove numbers
	tweet = remove_accents(tweet)
	tweet = p.clean(tweet)
	tweet = strip_punctuation(tweet)

	tweet	=	tweet.replace("XCEDILHAX","Ç")
	tweet	=	tweet.replace("XPAISX","PAÍS")

	tweet = re.sub("FORTE ABRAÇO"			, "FORTE_ABRAÇO"		,tweet)
	tweet = re.sub("PIC."					, " PIC."				,tweet)
	tweet = re.sub("HTTP"					, " HTTP"				,tweet)
	tweet = re.sub("FORTE ABRACO"			, "FORTE_ABRAÇO"		,tweet)
	tweet = re.sub("BOM DIA"				, "BOM_DIA"				,tweet)
	tweet = re.sub("BOA TARDE"				, "BOA_TARDE"			,tweet)
	tweet = re.sub("BOA NOITE"				, "BOA_NOITE"			,tweet)
	tweet = re.sub("JORNAL NACIONAL"		, "JORNAL_NACIONAL"		,tweet)
	tweet = re.sub("TRENDING TOPICS"		, "TRENDING_TOPICS"		,tweet)
	tweet = re.sub("REDES SOCIAIS"			, "REDES_SOCIAIS"		,tweet)
	tweet = re.sub("REDE SOCIAL"			, "REDES_SOCIAIS"		,tweet)
	tweet = re.sub("DE ACORDO"				, "DE_ACORDO"			,tweet)
	tweet = re.sub("PRESIDENTE BOLSONARO"	, "BOLSONARO"			,tweet)
	tweet = re.sub("AGENCIA LUPA"			, "AGENCIA_LUPA"		,tweet)
	tweet = re.sub("AGENCIALUPA"			, "AGENCIA_LUPA"		,tweet)
	tweet = re.sub("FAKE NEWS"				, ""					,tweet)
	tweet = re.sub("FAKENEWS"				, ""					,tweet)
	tweet = re.sub("GEORGE FLOYD"			, "FLOYD"				,tweet)
	tweet = re.sub("RICARDO SALLES"			, "SALLES"				,tweet)
	tweet = re.sub("OSMAR TERRA"			, "OSMAR_TERRA"			,tweet)
	tweet = re.sub("VAMOS JUNTOS"			, ""					,tweet)
	tweet = re.sub(" MA FE "				, " MÁ_FÉ "				,tweet)
	tweet = re.sub("VIDEOS MOSTREM"			, ""						,tweet			)
	tweet = re.sub("VIDEO MOSTRE"			, ""						,tweet			)
	tweet = re.sub("IMAGENS MOSTREM"		, ""						,tweet			)
	tweet = re.sub("IMAGEM MOSTRE"			, ""						,tweet			)
	tweet = re.sub("FOTO MOSTRE"			, ""						,tweet			)
	tweet = re.sub("FOTOS MOSTREM"			, ""						,tweet			)
	tweet = re.sub("MENSAGEM QUE FALA EM"	, ""						,tweet			)
	tweet = re.sub("QUE DIZ QUE"			, ""						,tweet			)
	tweet = re.sub("NAO E VERDADE QUE"		, ""						,tweet			)
	tweet = re.sub("PROJETO COMPROVA"		, ""						,tweet			)
	tweet = re.sub("PROJETOCOMPROVA"		, ""						,tweet			)
	tweet = re.sub("ESTADOS UNIDOS"			, "EUA"						,tweet			)
	tweet = re.sub("PACIENTES"				, "PACIENTE"				,tweet			)
	tweet = re.sub("GRETA THUNBERG"			, "GRETA"					,tweet			)
	tweet = re.sub("PAULO GUEDES"			, "GUEDES"					,tweet			)
	tweet = re.sub("HOSPITAL ALBERT EINSTEIN", "ALBERT_EINSTEIN"		,tweet			)
	tweet = re.sub("ALBERT EINSTEIN"		, "ALBERT_EINSTEIN"			,tweet			)
	tweet = re.sub("RICARDO STUCKERT"		, ""						,tweet			)

	#tweet = re.sub("MINISTERIO DA SAUDE"	, "MINISTERIO_DA_SAUDE"		,tweet			)
	#tweet = re.sub("MINISTERIO DA ECONOMIA"	, "MINISTERIO_DA_ECONOMIA"	,tweet			)
	#tweet = re.sub("MINISTERIO DA JUSTIÇA"	, "MINISTERIO_DA_JUSTIÇA"	,tweet			)
	#tweet = re.sub("MINISTERIO DA JUSTICA"	, "MINISTERIO_DA_JUSTIÇA"	,tweet			)

	tweet = re.sub("ANDRADE"				, "HADDAD"					,tweet			)
	tweet = re.sub("ALVARO DIAS"			, "ALVARO_DIAS"				,tweet			)
	tweet = re.sub("CABO DACIOLO"			, "DACIOLO"					,tweet			)
	tweet = re.sub("CIRO GOMES"				, "CIRO"					,tweet			)
	tweet = re.sub("GERALDO ALCKMIN"		, "ALCKMIN"					,tweet			)
	tweet = re.sub("GUILHERME BOULOS"		, "BOULOS"					,tweet			)
	tweet = re.sub("FERNANDO HADDAD"		, "HADDAD"					,tweet			)
	tweet = re.sub("JAIR BOLSONARO"			, "BOLSONARO"				,tweet			)
	tweet = re.sub("JOAO DORIA"				, "DORIA"					,tweet			)
	tweet = re.sub("JOAO AMOEDO"			, "AMOEDO"					,tweet			)
	tweet = re.sub("JOAO GOULART"			, "JOAO_GOULART"			,tweet			)
	tweet = re.sub("HENRIQUE MEIRELLES"		, "MEIRELLES"				,tweet			)
	tweet = re.sub("MARINA SILVA"			, "MARINA"					,tweet			)
	tweet = re.sub("VERA LUCIA"				, "VERA"					,tweet			)
	tweet = re.sub("PRIMEIRO TURNO"			, "PRIMEIRO_TURNO"			,tweet			)
	tweet = re.sub("SEGUNDO TURNO"			, "SEGUNDO_TURNO"			,tweet			)
	
	tweet = re.sub("CARLOS BOLSONARO"		, "CARLOS_BOLSONARO"		,tweet			)
	tweet = re.sub("EDUARDO BOLSONARO"		, "EDUARDO_BOLSONARO"		,tweet			)
	tweet = re.sub("FLAVIO BOLSONARO"		, "FLAVIO_BOLSONARO"		,tweet			)
	tweet = re.sub("RENAN BOLSONARO"		, "RENAN_BOLSONARO"			,tweet			)	
	tweet = re.sub("OLAVO DE CARVALHO"		, "OLAVO_DE_CARVALHO"		,tweet			)	
	tweet = re.sub("DONALD TRUMP"			, "TRUMP"					,tweet			)	

	#ESTADOS
	tweet = re.sub(	"ESPIRITO SANTO"		,	"ESPIRITO_SANTO"		,	tweet		)
	tweet = re.sub(	"MATO GROSSO"			,	"MATO_GROSSO"			,	tweet		)
	tweet = re.sub(	"MATO GROSSO DO SUL"	,	"MATO_GROSSO_DO_SUL"	,	tweet		)
	tweet = re.sub(	"MINAS GERAIS"			,	"MG"					,	tweet		)

	tweet = re.sub(	"RIO DE JANEIRO"		,	"RIO_DE_JANEIRO"		,	tweet		)
	tweet = re.sub(	"RIO GRANDE DO NORTE"	,	"RIO_GRANDE_DO_NORTE"	,	tweet		)
	tweet = re.sub(	"RIO GRANDE DO SUL"		,	"RIO_GRANDE_DO_SUL"		,	tweet		)
	tweet = re.sub(	"SANTA CATARINA"		,	"SANTA_CATARINA"		,	tweet		)
	tweet = re.sub(	"SAO PAULO"				,	"SP"					,	tweet		)
	tweet = re.sub(	"DISTRITO FEDERAL"		,	"DISTRITO_FEDERAL"		,	tweet		)
	tweet = re.sub(	"SAO JOSE DO RIO PRETO"	,	"SJRP"					,	tweet		)
	tweet = re.sub(	"S J DO RIO PRETO"		,	"SJRP"					,	tweet		)
	tweet = re.sub(	"RIO BRANCO"			,	"RIO_BRANCO"			,	tweet		)


	tweet = re.sub(	" BOM TRABALHO "		,	" "						,	tweet		)
	#Topicos da politica
	tweet = re.sub(	"FORO PRIVILEGIADO"		,	"FORO"					,	tweet		)
	tweet = re.sub(	"GOVERNO FEDERAL"		,	"GOVERNO_FEDERAL"		,	tweet		)
	tweet = re.sub(	"PARTIDOS"				,	"PARTIDO"				,	tweet		)	
	tweet = re.sub(	"POLITICOS"				,	"POLITICO"				,	tweet		)

	tweet = re.sub(	"ELEIÇOES"				,	"ELEIÇAO"				,	tweet		)	
	tweet = re.sub(	"PRESIDENTES"			,	"PRESIDENTE"			,	tweet		)

	tweet = re.sub(	"GOVERNADORES"			,	"GOVERNADOR"			,	tweet		)	
	tweet = re.sub(	"GOVERNADORAS"			,	"GOVERNADOR"			,	tweet		)	
	tweet = re.sub(	"GOVERNADORA"			,	"GOVERNADOR"			,	tweet		)
	tweet = re.sub(	"SENADORES"				,	"SENADOR"				,	tweet		)
	tweet = re.sub(	"SENADORAS"				,	"SENADOR"				,	tweet		)
	tweet = re.sub(	"SENADORA"				,	"SENADOR"				,	tweet		)
	tweet = re.sub(	"DEPUTADOS"				,	"DEPUTADO"				,	tweet		)
	tweet = re.sub(	"DEPUTADAS"				,	"DEPUTADO"				,	tweet		)
	tweet = re.sub(	"DEPUTADA"				,	"DEPUTADO"				,	tweet		)
	tweet = re.sub(	"PREFEITOS"				,	"PREFEITO"				,	tweet		)
	tweet = re.sub(	"PREFEITAS"				,	"PREFEITO"				,	tweet		)
	tweet = re.sub(	"PREFEITA"				,	"PREFEITO"				,	tweet		)
	tweet = re.sub(	"ASSESSORIA DE IMPRENSA",	"ASSESSORIA_DE_IMPRENSA",	tweet		)
	tweet = re.sub(	"PRECISA SABER"			,	""						,	tweet		)
	tweet = re.sub(	"COMECOU CIRCULAR"		,	""						,	tweet		)
	tweet = re.sub(	"SIGANOS WA"			,	""						,	tweet		)
	tweet = re.sub(	"BOLETIM DE FAKE NEWS NOVAS",	""					,	tweet		)

	tweet = re.sub(	"ROBO CHECADORA"		,		""					,	tweet		)
	tweet = re.sub(	"TIRA DUVIDAS"			,		""					,	tweet		)
	tweet = re.sub(	"DESENHAMOS FATOS SOBRE",		""					,	tweet		)


	tweet = re.sub(	" JANEIRO "					,		" "					,	tweet		)
	tweet = re.sub(	" FEVEREIRO "				,		" "					,	tweet		)
	tweet = re.sub(	" MARÇO "					,		" "					,	tweet		)
	tweet = re.sub(	" ABRIL"					,		" "					,	tweet		)
	tweet = re.sub(	" MAIO "					,		" "					,	tweet		)
	tweet = re.sub(	" JUNHO "					,		" "					,	tweet		)
	tweet = re.sub(	" JULHO "					,		" "					,	tweet		)
	tweet = re.sub(	" AGOSTO "					,		" "					,	tweet		)
	tweet = re.sub(	" SETEMBRO "				,		" "					,	tweet		)
	tweet = re.sub(	" OUTUBRO "					,		" "					,	tweet		)
	tweet = re.sub(	" NOVEMBRO "				,		" "					,	tweet		)
	tweet = re.sub(	" DEZEMBRO "				,		" "					,	tweet		)
	

	tweet = re.sub(	" NAO PERCA "			,	" "						,	tweet		)
	tweet = re.sub(	"CONDENADOS"			,	"CONDENADO"				,	tweet		)
	tweet = re.sub(	"CONDENADAS"			,	"CONDENADO"				,	tweet		)
	tweet = re.sub(	"CONDENADA"				,	"CONDENADO"				,	tweet		)
	tweet = re.sub(	"LADROES "				,	" LADRAO "				,	tweet		)
	tweet = re.sub(	" LADRAS "				,	" LADRAO "				,	tweet		)
	tweet = re.sub(	" LADRA "				,	" LADRAO "				,	tweet		)
	tweet = re.sub(	"BANDIDOS"				,	"BANDIDO"				,	tweet		)
	tweet = re.sub(	"BANDIDAS"				,	"BANDIDO"				,	tweet		)
	tweet = re.sub(	"BANDIDA"				,	"BANDIDO"				,	tweet		)
	tweet = re.sub(	"CORRUPTOS"				,	"CORRUPTO"				,	tweet		)
	tweet = re.sub(	"CORRUPTAS"				,	"CORRUPTO"				,	tweet		)
	tweet = re.sub(	"CORRUPTA"				,	"CORRUPTO"				,	tweet		)
	tweet = re.sub(	"PETISTAS"				,	"PETISTA"				,	tweet		)

	tweet = re.sub(	"BRASILEIROS"			,	"BRASILEIRO"			,	tweet		)
	tweet = re.sub(	"BRASILEIRAS"			,	"BRASILEIRO"			,	tweet		)
	tweet = re.sub(	"BRASILEIRA"			,	"BRASILEIRO"			,	tweet		)

	tweet = re.sub(	"NEGROS"				,	"NEGRO"					,	tweet		)
	tweet = re.sub(	"NEGRAS"				,	"NEGRO"					,	tweet		)
	tweet = re.sub(	"NEGRA"					,	"NEGRO"					,	tweet		)
	tweet = re.sub(	"INTERCEPT BRASIL"		,	"INTERCEPT"				,	tweet		)
	tweet = re.sub(	"JORNAL NACIONAL"		,	"JORNAL_NACIONAL"		,	tweet		)
	tweet = re.sub(	"JORNAL DA CIDADE ONLINE",	"JORNAL_DA_CIDADE_ONLINE",	tweet		)
	tweet = re.sub(	"FOLHA DE S.PAULO"		,	"FOLHA"		,	tweet		)
	tweet = re.sub(	"FOLHA DE S. PAULO"		,	"FOLHA"		,	tweet		)

	#ABREVIACOES DE INTERNET
	tweet = re.sub(	"VC"				,	"VOCE"				,	tweet		)
	tweet = re.sub(	"VCS"				,	"VOCE"				,	tweet		)


	#tweet = re.sub(r'\w+:\/{2}[\d\w-]+(\.[\d\w-]+)*(?:(?:\/[^\s/]*))*', '', tweet)
	#tweet =	re.sub(r'\b(?:a*(?:ha)+h?|(?:l+o+)+l+)\b|(?:k+a+)+k+\b', '', tweet )
	#tweet = re.sub(r'(\w)\1+', r'\1', tweet)
	tweet = tweet.split(' ')

	return ' '.join(tweet).split()


    
def pre_processor(tweet, stop_words=None, stem=None):
	"""
	Preprocess one post into a token list, or ``None`` if nothing remains.

	Args:
	    tweet (str): Raw post text.
	    stop_words (bool): When truthy, remove Portuguese stopwords plus any words
	        listed in an optional ``customstopwords.txt`` next to the script.
	    stem (bool): When truthy, apply the RSLP stemmer (Portuguese).

	Tokens of 30+ characters are dropped. The thesis pipeline calls this
	with ``stop_words=True`` and ``stem=None``.
	"""


	pattern	=	r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'

	# Only load NLTK resources that will actually be used: the RSLP
	# stemmer needs the 'rslp' data package and stopwords need the
	# 'stopwords' package (see README). Loading them unconditionally
	# made every run fail when stemming was not requested.
	stemmer			=	RSLPStemmer() if stem else None
	stop			=	[ x.upper() for x in stopwords.words('portuguese')] if stop_words else []

	try:
		with open("customstopwords.txt", encoding="utf-8") as f:
			customstopwords = f.read().splitlines()
	except FileNotFoundError:
		customstopwords = []
	customstopwords = customstopwords  + stop	

	k=	tweet.strip()
	t = format(k)
	t = [w for w in t if len(w)<30]
	if stop_words:
		t = [w for w in t if not w in customstopwords]
	if t:
		if stem:
			t = [stemmer.stem(item) for item in t]

		return t

	return None










