#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LDA baseline for short-text topic modeling (Gensim).

Reads the same CSV input, applies the same preprocessing and runs over
the same time windows as the proposed word-network method, so the
comparison in the thesis is made on identical data. For each window it
builds a Gensim dictionary, transforms the bag-of-words corpus with
TF-IDF and trains ``LdaMulticore``.
"""

import sys
import csv
import itertools
import pandas as pd
import time
import os
from csv import reader
from datetime import date,datetime,timedelta
import argparse
from argparse import RawTextHelpFormatter
from pre_processor import pre_processor

import gensim
from gensim.utils import simple_preprocess
from gensim.parsing.preprocessing import STOPWORDS
from nltk.stem import WordNetLemmatizer, SnowballStemmer
from nltk.stem.porter import *
from io import StringIO

from gensim import corpora, models
from pprint import pprint

#https://towardsdatascience.com/topic-modeling-and-latent-dirichlet-allocation-in-python-9bf156893c24

def	readOptions():
	"""
	Parse command-line options and return them as a dict.

	Common options: ``-i/--input`` and ``-o/--output`` (required) and
	``-r/--interval`` time-window length in days (default 7). The
	word-network CLI adds ``-a/--algorithm``; the LDA/LSA baselines add
	the required ``-t/--topics``.
	"""

	status = False

	parser = argparse.ArgumentParser(description = "Basic Usage",formatter_class=RawTextHelpFormatter)
	parser.add_argument("-i"	,	"--input"		, help = "CSV input File"				,	required = True		, default = "")
	parser.add_argument("-o"	,	"--output"		, help = "Output file name"				,	required = True		, default = "")
	parser.add_argument("-r"	,	"--interval"	, help = "interval of graph"			,	required = False	, default = '7')
	parser.add_argument("-t"	,	"--topics"		, help = "number of topics"				,	required = True		, default = '4')

	argument = parser.parse_args()

	if argument.input and argument.output:
		status = True

	if not status:
		print("Maybe you want to use -h for help")
		status = False 

	return {"success":status, "input":argument.input, "output":argument.output, "interval":argument.interval,  "topics":argument.topics}

def find_thread(tweet, dataframe, i, index_list,tid_list):
	"""
	Join consecutive posts posted within 120 seconds into one document.

	Recursively merges the next post of the ordered window when the time
	gap is at most two minutes, preserving chronological order, and
	returns the merged token list, the last consumed index and tweet ids.
	"""
	size =	len(index_list)
	tid_list.append(dataframe['t_id'][index_list[i]])
	if ( (i+1) <size ):	
			time1			=	dataframe['time'][index_list[i]]
			time2			=	dataframe['time'][index_list[i+1]]
			elapsedTime		=	(	datetime.combine(date.today(), time2) - datetime.combine(date.today(), time1)	).total_seconds()		
			if	(	abs(elapsedTime)	<= 120):
				if (elapsedTime	>0	):
					new_tweet	=	tweet + dataframe['tweet'][index_list[i+1]]
				else:
					new_tweet	=	dataframe['tweet'][index_list[i+1]] + tweet

				return find_thread(new_tweet, dataframe, i+1, index_list, tid_list)

			else:
				return tweet,i,tid_list				

	else:
		return tweet, i	,tid_list	

def lemmatize_stemming(text):
	"""
	Lemmatize (verb form) then stem a token.

	Note: relies on a module-level ``stemmer`` from the original research
	setup and is not used by the current pipeline.
	"""
	return stemmer.stem(WordNetLemmatizer().lemmatize(text, pos='v'))

def preprocess(text):
	"""
	Tokenize text with Gensim, dropping English stopwords and short tokens.
	"""
	result = []
	for token in gensim.utils.simple_preprocess(text):
		if token not in gensim.parsing.preprocessing.STOPWORDS and len(token) > 3:
			result.append(token)
	return result

def save_topics(path, lda_model , n_topics, fileName):
	"""
	Write LDA topics (id and weighted words) to a text file.
	"""

	f=open(	 path+'/'+fileName+'.txt', 'w'	)
	f.write("Topics informations\n\n")
	f.write("Number of topics: "+str(n_topics)+"\n\n")
	for idx, topic in lda_model.print_topics(-1):
		f.write('\nTopic: {} \nWords: {}'.format(idx, topic))
		f.write('\n')	
	f.close()


def period_loop(path, single_date, end_date, interval, df, n_topics, outputfile):
	"""
	Train LDA over consecutive time windows of ``interval`` days.

	Per window: merge threads, tokenize with :func:`preprocess`, build a
	Gensim dictionary (terms in at most half the documents), transform
	bag-of-words with TF-IDF and train ``LdaMulticore`` with 2 passes and
	4 workers, saving topics to a dated subfolder.
	"""

	while single_date <=(end_date):
		since			=	single_date
		until			=	since	+	timedelta(days=interval)
		date_string		=   since.strftime("%Y-%m-%d")+"_"+until.strftime("%Y-%m-%d")	
		print("\n\t***")
		print(since, until)
		mask			=	(df['date'] >= since) & (df['date'] <= until)
		d				=	df.loc[mask]
		size			=	len(d.index)
		print("Number of tweets: "+str(size))
		index_list		=	list(d.index)
		if size > 1: 
			lda_path	=	 path+"/"+outputfile+"_"+date_string
			os.makedirs(lda_path, exist_ok = True)
		i 				=	0
		document		=	""
		while i <len(index_list):
			if size >1:
				tweet,index,t_id_list = find_thread(d['tweet'][index_list[i]], d, i, index_list, [])
				i			=	index
				i			=	i + 1
				tweet		=	' '.join(map(str, tweet))+'\n' 
				document	=	document+tweet

		if size >1:
			raw_string	=	StringIO(document)
			df_raw		=	pd.read_csv(raw_string, names=['doc'], header=None)
			processed_docs = df_raw['doc'].map(preprocess)
			dictionary = gensim.corpora.Dictionary(processed_docs)
			dictionary.filter_extremes(no_below=1, no_above=0.5, keep_n=100000)
			bow_corpus = [dictionary.doc2bow(doc) for doc in processed_docs]
			tfidf = models.TfidfModel(bow_corpus)
			corpus_tfidf = tfidf[bow_corpus]
			#lda_model 		= gensim.models.LdaMulticore(bow_corpus, num_topics=n_topics, id2word=dictionary, passes=2, workers=2)
			lda_model		= gensim.models.LdaMulticore(corpus_tfidf, num_topics=n_topics, id2word=dictionary, passes=2, workers=4)
			save_topics(lda_path, lda_model , n_topics, "topics")

		single_date		=	until+timedelta(days=1)


def main(argv):
	"""
	Read the input CSV, preprocess posts and run the whole-period and
	per-window analyses.

	Input rows are ``datetime,id,author,text`` with datetime formatted as
	``YYYY-MM-DD HH:MM:SS``; posts with at most one token after
	preprocessing are dropped.
	"""

	result	=	readOptions()
	if	not result.get("success"):
		exit(1)

	result	=	readOptions()

	inputfile		=	result.get("input")
	outputfile		=	result.get("output")
	interval		=	int(	result.get("interval")	) 
	n_topics		=	int(	result.get("topics")	) 

	path			= "./"+outputfile+"_LDA"
	os.makedirs(path, exist_ok = True)


	with open(inputfile, 'r') as read_obj:
		csv_reader = reader(read_obj)
		next(csv_reader, None) 
		data = list(csv_reader)

	df		=	pd.DataFrame(columns=['date', 'time','t_id','tweet'])	

	#Preprocessing and create dataframe
	for i in range(len(data)):
		date_time			=	datetime.strptime(data[i][0], '%Y-%m-%d %H:%M:%S')
		date				=	date_time.date()
		time				=	date_time.time()
		t_id				=	data[i][1]
		t					=	pre_processor(data[i][3], stop_words=True, stem=None)	
		if t and (len(t)>1):
			df.loc[i]=	[date,time,t_id,t]
			start_date	=	df.iloc[0]['date']
			end_date	=	df.iloc[-1]['date']


	single_date		=	start_date
	all_days		=	abs((end_date - start_date).days)
	period_loop(path, single_date, end_date, all_days, df, n_topics, outputfile)
	single_date		=	start_date
	period_loop(path, single_date, end_date, interval, df, n_topics, outputfile)

if __name__ == "__main__":
	main(sys.argv[1:])
