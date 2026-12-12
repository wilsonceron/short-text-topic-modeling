#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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

import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
import umap
from sklearn.utils.extmath import randomized_svd
from sklearn.cluster import KMeans
from io import StringIO


def	readOptions():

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

def save_topics(path, terms, VT, n_topics, fileName):

	f=open(	 path+'/'+fileName+'.txt', 'w'	)
	f.write("Topics informations\n\n")
	f.write("Number of topics: "+str(n_topics)+"\n\n")
	for i, comp in enumerate(VT):
			terms_comp = zip(terms, comp)
			sorted_terms = sorted(terms_comp, key= lambda x:x[1], reverse=True)[:7]
			f.write("\tTopic "+str(i)+": \n")
			for t in sorted_terms:
				f.write('\t\t'+t[0]+'\n')
			f.write("\n")
	f.close()



def save_clusters(path, X, U, Sigma, num_clusters, fileName):

	km = KMeans(n_clusters=min(num_clusters, X.shape[0]), n_init=10)
	km.fit(X)
	clusters = km.labels_.tolist()

	fig = plt.figure(figsize=(7, 5),facecolor='k', edgecolor='blue', dpi=100)
	plt.axis('off')
	plt.tight_layout(pad=0)
	X_topics=U*Sigma
	embedding = umap.UMAP(n_neighbors=max(2, min(100, X.shape[0] - 1)), min_dist=0.5, random_state=12).fit_transform(X_topics)
	plt.scatter(embedding[:, 0], embedding[:, 1], c = clusters, s = num_clusters )
	plt.savefig ( path+'/'+fileName+'.png', bbox_inches='tight')
	plt.cla()
	plt.clf()    
	plt.close(fig)

def period_loop(path, single_date, end_date, interval, df, n_topics, outputfile):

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
			lsa_path	=	 path+"/"+outputfile+"_"+date_string
			os.makedirs(lsa_path, exist_ok = True)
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
			vectorizer	=	TfidfVectorizer(max_features=10000, max_df = 0.5, use_idf = True, ngram_range=(1,3))
			X			=	vectorizer.fit_transform(df_raw['doc'])
			print(X.shape) # check shape of the document-term matrix
			terms = vectorizer.get_feature_names_out()


			# applying lsa //////////////////////////////

			
			n_components = max(1, min(n_topics, min(X.shape) - 1))
			U, Sigma, VT = randomized_svd(X, n_components=n_components, n_iter=100, random_state=122)

			save_topics(lsa_path, terms, VT, n_topics, "topics")
			save_clusters(lsa_path, X, U, Sigma, n_topics, "clusters")

		single_date		=	until+timedelta(days=1)


def main(argv):

	result	=	readOptions()
	if	not result.get("success"):
		exit(1)

	result	=	readOptions()

	inputfile		=	result.get("input")
	outputfile		=	result.get("output")
	interval		=	int(	result.get("interval")	) 
	n_topics		=	int(	result.get("topics")	) 

	path			= "./"+outputfile+"_LSA"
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
