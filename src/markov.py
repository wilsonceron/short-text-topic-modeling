#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Command-line entry point for the proposed topic-modeling method.

Reads a CSV of timestamped short posts, preprocesses the text, groups
consecutive posts from the same thread, and for the whole period and
each time window builds a weighted word-transition network whose
communities are interpreted as topics.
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
import markovChain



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
	parser.add_argument("-a"	,	"--algorithm"	, help = "Comunity detection algorithm"	,	required = False	, default = 'Walktrap')
	parser.add_argument("-i"	,	"--input"		, help = "CSV input File"				,	required = True		, default = "")
	parser.add_argument("-o"	,	"--output"		, help = "Output file name"				,	required = True		, default = "")
	parser.add_argument("-r"	,	"--interval"	, help = "interval of graph"			,	required = False	, default = '7')

	argument = parser.parse_args()

	if argument.input and argument.output:
		status = True

	if not status:
		print("Maybe you want to use -h for help")
		status = False 

	return {"success":status, "input":argument.input, "output":argument.output, "interval":argument.interval,  "algorithm":argument.algorithm }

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


	
def tweets_stats(path, filename, tweets, words, n_tweets):
	"""
	Write corpus statistics (post/word counts, lexical diversity) to a file.
	"""
	with open(path+'/'+filename+'_stats.txt', 'w') as filehandle:
		filehandle.write( "Numero de tweets = %d\n" % n_tweets	)
		filehandle.write( "Numero de palavras = %d\n" % len(words)	)
		filehandle.write( "Numero de palavras difrentes = %d\n" % len(list(set(words))	)	)
		filehandle.write( 'Diversidade lexica= {}.\n'.format( 1.0*len(list(set(words)))/len(words) )	)
		filehandle.write( 'Media de palavras por tweet = {}.\n'.format( 1.0*sum([len(t) for t in tweets])/n_tweets )	)


def period_loop(path, single_date, end_date, interval, df, algorithm, outputfile):
	"""
	Build word networks over consecutive time windows of ``interval`` days.

	Per window: merge threads, build the weighted word-transition
	network, save corpus statistics and the edge list, and run community
	detection with the chosen ``algorithm`` (Walktrap by default).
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
		tweets_list		=	d['tweet'].tolist()
		words			=	list(itertools.chain(*tweets_list))
		if size > 1: 
			chain_path	=	 path+"/"+outputfile+"_"+date_string
			markov			=	markovChain.MarkovChain(chain_path,outputfile, words )
			tweets_stats(chain_path, "tweets", tweets_list, words, size)
		i 				=	0
		while i <len(index_list):
			if size >1:
				tweet, index, t_id_list	=	find_thread(d['tweet'][index_list[i]], d, i, index_list, [])
				markov.makingEdges(t_id_list , tweet )
				i		=	index
				i		=	i + 1
				print(t_id_list,tweet)
				#print()
		if size >1:
			markov.addingEdges()
			markov.export(chain_path)
			markov.save_edges(chain_path, "edges")
			markov.communityDetection(chain_path,algorithm)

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

	algorithm		=	result.get("algorithm")
	inputfile		=	result.get("input")
	outputfile		=	result.get("output")
	interval		=	int(	result.get("interval")	) 

	path			= "./"+outputfile+"_markov"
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
	period_loop(path, single_date, end_date, all_days, df, algorithm, outputfile)
	single_date		=	start_date
	period_loop(path, single_date, end_date, interval, df, algorithm, outputfile)

if __name__ == "__main__":
	main(sys.argv[1:])
