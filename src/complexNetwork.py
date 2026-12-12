import igraph
import numpy as np
import time
import os
import pandas as pd
import collections
from random import randint
from wordcloud import WordCloud,ImageColorGenerator
from PIL import Image
import matplotlib.pyplot as plt
import itertools

#https://stackoverflow.com/questions/21976889/plotting-communities-with-python-igraph

class ComplexNetwork:


	def __init__( self, path, name, matrix=None ):
	
		self.name			=	name		
		self.path			=   path
		self.communityPath 	=  ""
		os.makedirs(self.path, exist_ok = True)
		if matrix is None:
			self.g	=	igraph.Graph(directed=True)	
		else:
			self.g 	=	igraph.Graph.Weighted_Adjacency((matrix).tolist(), mode = 'undirected',attr="weight", loops=False )

	def add_vertices(self,n):
		self.g.add_vertices(n)

	def set_vs(self, attr, value ):
		self.g.vs[attr]=value
	
	def set_es(self, attr, value ):
		self.g.es[attr]=value

	def add_edge(self, s,t, w=None ):
		if w is None:
			self.g.add_edge(s,t)
		else:
			self.g.add_edge(s,t,weight=w)

	def getPath(self):
		return self.path

	def writePickle(self,filename):
		self.g.write_pickle(self.path+"/"+filename+".pickle")

	def getDiameter (self):
		return  self.g.diameter( directed = False )

	def getShortest_paths(self):
		return  self.g.shortest_paths()

	def getShortestPathMean (self):

		path=self.g.shortest_paths()
		line = len(path) 
		mean = np.zeros(line)	 
		for  i in range (0,line ):
			count=0
			size=len(path[i])
			for j in range(0,size):
				if ( path[i][j] == np.inf ):
					path[i][j] = 0
					count+=1
					if (size-count-1) <= 0:
						mean[i]	= 0
					else:
						mean[i]	= np.sum(path[i])/(size-count-1) 

		self.g.vs["shortestPathMean"]	=	mean
		return mean



	def getNumberOfEdges (self):
		return  len( self.g.get_edgelist() )


	def getNumberOfVertices (self):
		return  len( self.g.degree() )	


	def getAverageDegree (self):
		return igraph.mean( self.g.degree() )

	def getDegreeDistribution(self):
		return self.g.degree_distribution()

	def getDensity (self):
		return  self.g.density()


	def getAveragePath (self):
		return  self.g.average_path_length()   	 


	def getAverageClustering (self):
		return  self.g.transitivity_undirected()


	def getNumberOfComponents(self):
		return  self.g.components() 

	def getSizeOfBiggestComponent(self):
		return  max(list(map(len,  self.g.components())))


	def getDensity (self):
		return  self.g.density()

	def getDegree (self):
		degree				=	self.g.degree()
		self.g.vs["degree"]	=	degree
		return	degree


	def getStrength (self):
		weightedDegree				=	self.g.strength()
		self.g.vs["weightedDegree"]	=	weightedDegree

		return  weightedDegree


	def getCloseness (self):
		closeness				=	self.g.closeness()
		self.g.vs["closeness"]	=	closeness

		return  closeness


	def getBetweenness (self):
		betweenness					=	self.g.betweenness()
		self.g.vs["betweenness"]	=	betweenness

		return  betweenness


	def getPagerank (self):
		pagerank				=	self.g.pagerank()
		self.g.vs["pagerank"]	=	pagerank

		return pagerank


	def getClusterCoeficient (self):

		clusterCoeficient				=	self.g.transitivity_local_undirected()
		self.g.vs["clusterCoeficient"]	=	clusterCoeficient

		return  clusterCoeficient


	def getEigenvectorCentrality(self):
		eigenvectorCentrality				=	self.g.eigenvector_centrality()
		self.g.vs["eigenvectorCentrality"]	=	eigenvectorCentrality

		return  eigenvectorCentrality



	def setMetrics(self):
		self.getDegree					()
		#self.getStrength				()
		self.getCloseness				()
		self.getBetweenness				()
		#self.getPagerank				()
		#self.getClusterCoeficient		()
		#self.getEigenvectorCentrality	()
		#self.getShortestPathMean		()	


	def saveVertexClustering( self, clusters, fileName):

		f=open(	fileName + ".txt" , 'w'	)
		for i in range(len(clusters) ):
			for cluster in  clusters[i]:
				f.write(str(cluster)+" " )
			f.write("\n")
		f.close()
		return True


	def findLargestCluster(self):
		return self.g.clusters().giant()		


	def getVertexColors(self, cluster):

		coloringPalette	= igraph.drawing.colors.ClusterColoringPalette( len(	 cluster	)	)
		rgba 			= coloringPalette.get_many( cluster.membership )
		htmlColors		= list(	map( igraph.drawing.colors.color_to_html_format	,  rgba )	) 

		return htmlColors


	def communityInfo( self, vertexClustering ):
		info=[]
		vertices = self.getNumberOfVertices()
		for i in range(0, len( vertexClustering ) ):
			commSize = len( vertexClustering[i])	
			info.append( [i , commSize , (commSize)/vertices] )
	
		for i in range(0,len( vertexClustering )):
			print(info[i])		

		return info  			
				


	def export(self,filename, fileFormat,path) :

		self.setMetrics()
		self.g.save(path+"/"+filename+"."+fileFormat, format =fileFormat)
			
		return True


	def	selectAlgorithm(self, algorithmName):
		gcopy	= self.g.copy()
		self.g	= self.findLargestCluster()

		if algorithmName in ['Betweenness', 'Fastgreedy', 'Walktrap' ]:
			if algorithmName == 'Betweenness':
				dendrogram 	= self.g.community_edge_betweenness(weights="weight")

			if algorithmName == 'Fastgreedy':
				dendrogram 	= self.g.community_fastgreedy(weights="weight")

			if algorithmName == 'Walktrap':
				dendrogram 	= self.g.community_walktrap(weights="weight", steps=128)

			try:
				d			=	dendrogram.optimal_count
				print("Community detection algorithm: "+algorithmName)
				print("Dendrogram optimal_count: "+str(d))
				comms 		= dendrogram.as_clustering()

			except Exception as e:
				print(e)
				comms 		= dendrogram.as_clustering()								

		else:
			if algorithmName == 'Spinglass':
				comms		= self.g.community_spinglass(weights= self.g.es['weight'])

			if algorithmName 	==	'Modularity':
				comms			=	self.g.community_optimal_modularity(weights= self.g.es['weight'])

			if algorithmName	== 'Label_propagation':
				comms			=	self.g.community_label_propagation(weights= self.g.es['weight'])

			if algorithmName	==	'Multilevel':
				comms			=	self.g.community_multilevel(weights= self.g.es['weight'])

			if algorithmName	== 'Eigenvector':
				comms			=	self.g.community_leading_eigenvector(weights= self.g.es['weight'])

			if algorithmName	==	'Infomap':
				comms			=	self.g.community_infomap(edge_weights="weight")

			elif algorithmName	==	'Leiden':
				comms			=	self.g.community_leiden(weights="weight")

			else:
				comms 		= function()

		
		#self.g.vs['color'] 	= self.getVertexColors(	comms	)
		self.g.vs['group']	= comms.membership

		self.saveVertexClustering(	comms	,	self.path+'/'+algorithmName+'_clusters'	)

		self.g	 =	gcopy 	

		return { "success":True, "comms":comms }
		


	def communityDetection(self, path, algorithm,word_freq, tweets):

		start_time = time.time()
		result  = self.selectAlgorithm(	algorithm	)
		runTime	= time.time() - start_time


		if result.get('success') == True:
			comms	= result.get('comms')
			self.comms_to_cloud(path,comms,word_freq, algorithm, tweets)
			return { "success": True,  "message" : "\nThe execution of the community detection algorithm "+algorithm+ " was successful", "runTime":runTime, "comms": comms  }


		return	{ "success": False,  "message" : "\nThe execution of the community detection algorithm "+algorithm+ " was not successful", "runTime":runTime  }



	def generate_wordcloud(self,path, d, mask, filename):

		#remove zeros
		dictionary = {key:val for key, val in d.items() if val > 0.0}

		if dictionary:
			word_cloud = WordCloud(width = 1920, height = 1920, background_color='white', mode="RGBA", mask=mask).generate_from_frequencies(dictionary)
			fig = plt.figure(figsize=(20,20),facecolor='k', edgecolor='blue', dpi=100)
			plt.imshow(word_cloud)
			plt.axis('off')
			plt.tight_layout(pad=0)
			plt.savefig ( path+'/'+filename+'.png', bbox_inches='tight')
			plt.cla()
			plt.clf()    
			plt.close(fig)


	def save_comm_Info( self, path, fileName, g_size, g_edges,comms_size, n_edges, comms_percent, algorithm, total_tweets, c_tweets, comm_tweets_percent):

		f=open(	 path+'/'+fileName+'_info.txt', 'w'	)
		f.write("Some informations\n\n ")
		f.write("Graph information\n\n ")
		f.write("Number of threads and tweets: "+str(total_tweets)+"\n\n ")
		f.write("N° of vertices:\t\t\t\t"+str(g_size)+"\n ")
		f.write("N° of edges:\t\t\t\t\t"+str(g_edges)+"\n")
		f.write("\n Community information\n\n ")
		f.write("Number of threads and tweets:\t"+str(c_tweets)+"\n ")
		f.write("Community percent of tweets:\t"+str(	comm_tweets_percent	)+"%\n\n ")
		f.write("Community detection algorithm: "+algorithm +"\n ")
		f.write("N° of vertices:\t\t\t\t"+str(comms_size)+"\n ")
		f.write("N° of edges:\t\t\t\t\t"+str(n_edges)+"\n")
		f.write("\nCommunity percent of graph:\t"+str(	comms_percent	)+"%\n ")

		f.close()

		return True




	def export_dict(self, path, filename, data, header):
		if data:
			data = dict(sorted(data.items(), key=lambda v: v[1], reverse=True))
			with open(path+'/'+filename+'.csv', 'w') as filehandle:
				filehandle.write("Word\t"+header+'\n')
				for key,value in data.items():
					if header in ["Closeness","Betweenness" ]:	
						filehandle.write('%s\t%f\n' % (key,round(value,2)))
					else:
						filehandle.write('%s\t%d\n' % (key,value))

	def dict_to_chart_bar(self, path, filename, data):

		if data:
			data = dict(sorted(data.items(), key=lambda v: v[1], reverse=True))
			labels = []
			numbers = []
			total = 0

			for key, value in data.items():
				labels.append(key)
				numbers.append(value)
				total += value
			index = np.arange(len(labels))
			plt.figure(figsize=(40,10))
			plt.bar(index,numbers,width = 0.4  )
			plt.xticks(index, labels, fontsize=8, rotation=90)
			plt.ylabel('count', fontsize=10)
			plt.title("total data: {}".format(total))
			plt.savefig ( path+'/'+filename+'.png', bbox_inches='tight')
			plt.cla()
			plt.clf()    
			plt.close()

	def save_edges(self,path, fileName, graph=None):
		if graph:
			g	=	graph
		else:
			g	=	self.g

		df		=	pd.DataFrame({'Source':pd.Series([], dtype='str'),
                   'Target':pd.Series([], dtype='str'),
                   'Weight':pd.Series([], dtype='int')}	)	
		i	= 0
		for e in g.es:
			df.loc[i]	=	[g.vs[e.source]['label'], g.vs[e.target]['label'],e['weight']]
			i			=	i+1

		df				=	df.sort_values(by='Weight', ascending=False)
		df.to_csv (path+'/'+fileName+'.csv', index = False, header=True)	


	def get_wid_fromTweet(self, tweet,g):
		t_id_list, words	= tweet
		wid_list	=	[]
		words_list	=	[]

		success	=	True
		size	=	len(words)
		for i in range(0,size):
			#Somente tem um tweet se todas arestas do tweet estão no grafo
			try:
				wid_list.append(	(g.vs.find(wid=words[i][0]).index		,	g.vs.find(wid=words[i][1]).index)	)
				words_list.append(	g.vs.find(wid=words[i][0])['label'])
				if i == (size-1):
					words_list.append(	g.vs.find(wid=words[i][1])['label'])
			except:
				success = False 
				pass

		if	success:
			return 	t_id_list, set(wid_list),words_list 	

		#tweets parciais
		#if words_list:
		#		return 	t_id_list, set(wid_list),words_list 	

		return 	[], {},[]

		

	def get_tweets(self,path, filename, tweets, g):
		edges			=	set(g.get_edgelist())
		file_string="tweet_id,tweet\n"

		i				=	0
		for tweet in tweets:
			t_id_list, wid_set,words_list =	self.get_wid_fromTweet(tweet, g)
			if wid_set:
				if  wid_set.issubset(edges):
					i			=	i	+	1
					file_string	=	file_string	+	' '.join(t_id_list)+','+' '.join(words_list)+'\n'

		if i > 0:
			f	=	open(	path+'/'+filename+'.csv', 'w'	)
			f.write(file_string)	
			f.close()	

		return i






	def	comms_to_cloud(self, path, comms,word_freq, algorithm, tweets):


		total_tweets	=	self.get_tweets(self.path,'tweets',tweets, self.g)
	
		# Optional word-cloud mask from the original research setup;
		# the image is not part of this repository, so fall back to
		# a plain rectangular cloud when it is absent.
		mask_path = './assets/bird.png'
		mask = np.array(Image.open(mask_path)) if os.path.exists(mask_path) else None

		#
		comms				=	comms.subgraphs()
		comms.sort(key=igraph.Graph.vcount, reverse=True)

		comms_size			=	list(	map(igraph.Graph.vcount,comms)	)
		g_size				=	self.getNumberOfVertices()
		g_edges				=	self.getNumberOfEdges()
		comms_percent		=	100*np.array(comms_size)/ g_size		
		comms_percent 		= [ round(elem, 2) for elem in comms_percent ]


		self.generate_wordcloud(self.path, word_freq, mask, "graph_word_cloud" )
		self.dict_to_chart_bar(self.path, "words_frequency", word_freq)
		self.export_dict(self.path, 'words_Frequency', word_freq, 'Frequency')
		self.g.save(self.path+"/graph.gml", format ='gml')


		print("\tSaving word frequency - filtred degree >10...")

		gcopy				=	self.g.copy()
		vertices			=	self.g.vs.select(_degree_lt=10)
		self.g.delete_vertices(vertices)
		words				=	self.g.vs['label'] 
		word_comm			=	{word: word_freq[word] for word in words}

		self.generate_wordcloud(self.path,word_comm, mask, 'graph_word_cloud_filtred_d10')
		self.export_dict(self.path, 'words_Frequency_filtred_d10', word_comm, 'Frequency')

		self.g				=	gcopy


		#loop for each comm	
		size = len( comms_size)
		if size > 5:
			size = 5
		for i in range ( 0, size ):	

			c			=	comms[i]
			n_edges		=	c.ecount()

			os.makedirs(self.path+'/comm_'+str(i)+'_'+str(comms_percent[i]), exist_ok = True)
			cloud_path	=	self.path+'/comm_'+str(i)+'_'+str(comms_percent[i])
			c.save(cloud_path+"/"+'comm_'+str(i)+".gml", format ='gml')
			print("Community: "+str(i)+"\n")		
			print("\tSaving list of edges...")
			self.save_edges(cloud_path, "edges", c)

			c_tweets	=	self.get_tweets(cloud_path, 'comm_'+str(i)+'_tweets', tweets,c)

			if total_tweets>0:
				comm_tweets_percent		=	round( 	(100.*c_tweets)/total_tweets,2	)
			else:
				comm_tweets_percent		=	0

			self.save_comm_Info( cloud_path, 'comm_'+str(i), g_size, g_edges, comms_size[i], n_edges, comms_percent[i], algorithm, total_tweets, c_tweets, comm_tweets_percent	)

			print("\tSaving degree information...")
			words				=	c.vs['label'] 
			degrees				=	c.degree() 
			word_degree			=	dict(zip(words, degrees))
			self.export_dict(cloud_path, 'word_degree', word_degree, 'Degree')
			self.generate_wordcloud(cloud_path,word_degree, mask, 'degree')

			print("\tSaving word frequency...")
			word_comm			=	{word: word_freq[word] for word in words}
			self.dict_to_chart_bar(cloud_path, "words_frequency", word_comm)
			self.generate_wordcloud(cloud_path,word_comm, mask, 'community_words')
			self.export_dict(cloud_path, 'words_Frequency', word_comm, 'Frequency')

			print("\tSaving betweenness information...")			
			betweenness			=	c.betweenness() 
			word_betweenness	=	dict(zip(words, betweenness))
			self.export_dict(cloud_path, 'word_betweenness', word_betweenness, 'Betweenness')
			self.generate_wordcloud(cloud_path,word_betweenness, mask,'betweenness')

			print("\tSaving closeness information...")	
			closeness			=	c.closeness()
			word_closeness		=	dict(zip(words, closeness))
			self.export_dict(cloud_path, 'word_closeness', word_closeness, 'Closeness')
			self.generate_wordcloud(cloud_path,word_closeness, mask, 'closeness')


			print("\tSaving word frequency - filtred degree >2...")
			vertices			=	c.vs.select(_degree_lt=2)
			c.delete_vertices(vertices)
			words				=	c.vs['label'] 
			word_comm			=	{word: word_freq[word] for word in words}
			self.generate_wordcloud(cloud_path,word_comm, mask, 'community_words_filtred')
			self.export_dict(cloud_path, 'words_Frequency_filtred', word_comm, 'Frequency')

			print()

	def plot(	self, filename,	mylayout=None , membership=None):

		if mylayout is None:
			mylayout= "large"	

		if membership is not None:
			gcopy = self.g.copy()
			edges = []
			edges_colors = []

			for edge in self.g.es():
				if membership[edge.tuple[0]] != membership[edge.tuple[1]]:
					edges.append(edge)
					edges_colors.append("gray")
				else:
					edges_colors.append("black")

			gcopy.delete_edges(edges)
			layout = gcopy.layout(mylayout)
			self.g.es["color"] = edges_colors

		else:
			layout = self.g.layout( mylayout )
			self.g.es["color"] 				= "gray"

		visual_style						= {}
		visual_style["vertex_label_dist"] 	= 0
		visual_style["vertex_shape"] 		= "circle"
		visual_style["edge_color"] 			= self.g.es["color"]
		visual_style["bbox"] 				= (2000, 2000)
		visual_style["vertex_size"] 		= 30
		visual_style["layout"] 				= layout
		visual_style["margin"] 				= 40
		#visual_style["edge_label"] 		= self.g.es["weight"]

		for vertex in self.g.vs():
			vertex["label"] = vertex.index

		if membership is not None:
			colors = []
		
			for i in range(0, max(membership)+1):
				colors.append('%06X' % randint(0, 0xFFFFFF))
		
			for vertex in self.g.vs():
				vertex["color"] = str('#') + colors[membership[vertex.index]]
		
			visual_style["vertex_color"] = self.g.vs["color"]

		if membership is not None:	
			igraph.plot(self.g,  self.path+"/"+filename+".svg", mark_groups = True, **visual_style)
		else:
			igraph.plot(self.g,  self.path+"/"+filename+".svg", **visual_style)


